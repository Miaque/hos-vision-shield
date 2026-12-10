"""Finite media processing: preserve source clocks and compressed AAC payloads."""

from fractions import Fraction
from contextlib import ExitStack, contextmanager
from queue import Full, Queue
import threading
import time
from pathlib import Path
from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING

import av
import numpy as np

from vision_shield.redaction import redact, FrameRedactor
from vision_shield.detection.timing import snapshot
from vision_shield.media.plate_lookahead import PlateLookahead
if TYPE_CHECKING:
    from vision_shield.detection import Detector


class OutputWorker:
    """Runs every output-container operation for one connection on a single thread, in submission order.

    The queue holds one frame: the main thread detects frame N+1 while this thread encodes and muxes
    frame N, and blocks (backpressure, no dropping) when encoding falls behind.
    """

    def __init__(self, name="media-output", depth=1, init=None):
        self.queue = Queue(maxsize=depth)
        self.error, self.phase, self.abort = None, "video_encode", False
        self.init = init
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self):
        if self.init is not None:
            try:
                self.init()  # e.g. make the CUDA context current for NVENC on this thread
            except BaseException as error:
                self.error = error
        while True:
            item = self.queue.get()
            if item is None:
                return
            handle, sample = item
            if self.error is not None or self.abort:
                continue  # keep draining so submit() never blocks after a failure
            try:
                handle(sample)
            except BaseException as error:  # surfaced on the main thread by raise_error()
                self.error = error

    def raise_error(self):
        if self.error is not None:
            raise self.error

    def submit(self, handle, sample):
        self.raise_error()
        while True:
            if not self.thread.is_alive():
                # A frame submitted after close() would never be written; fail loudly instead of blocking forever.
                raise RuntimeError(f"{self.thread.name} is closed")
            try:
                self.queue.put((handle, sample), timeout=0.2)
                return
            except Full:
                self.raise_error()

    def close(self, abort=False):
        if not self.thread.is_alive():
            return
        self.abort = self.abort or abort
        self.queue.put(None)
        self.thread.join()


@contextmanager
def abort_on_error(worker):
    """Exits before the output container: stop the output thread before the container is closed.

    Frames already handed over before a main-thread failure are still written (at most `depth` frames),
    matching the serial path where they were published before the failing frame was reached. After the
    output thread itself failed, the remaining queue is skipped.
    """
    try:
        yield
    except BaseException:
        if worker:
            worker.close()
        raise


def check_dimensions(width: int, height: int, config: dict) -> None:
    """Enforce the same bound on metadata and every decoded frame before RGB allocation."""
    if width > config["max_video_width"] or height > config["max_video_height"]:
        raise ValueError("Video dimensions exceed limit")


def check_streams(reader, config, *, audio_codecs=("aac",), audio_enabled=True):
    """验证实际消费的媒体轨道；静音实时任务不受被忽略的音轨限制。"""
    audio = reader.streams.audio if audio_enabled else []
    if len(reader.streams.video) != 1 or len(audio) > 1:
        raise ValueError("Exactly one video and at most one audio track are supported")
    video = reader.streams.video[0]
    if video.codec_context.name != "h264":
        raise ValueError("H.264 required")
    check_dimensions(video.width, video.height, config)
    if audio and audio[0].codec_context.name not in audio_codecs:
        raise ValueError("Unsupported audio codec")
    return video


def masked_frame(frame: av.VideoFrame, detector: "Detector | FrameRedactor", origin: Fraction = Fraction(0)) -> av.VideoFrame:
    if frame.pts is None or frame.time_base is None or frame.rotation % 90:
        raise ValueError("Unsupported video timestamp or orientation")
    pixels = frame.to_ndarray(format="rgb24")
    if frame.rotation:
        pixels = np.rot90(pixels, frame.rotation // 90).copy()
    masked = detector.apply(pixels, float(frame.pts * frame.time_base)) if isinstance(detector, FrameRedactor) else redact(pixels, detector.detect(pixels))
    output = av.VideoFrame.from_ndarray(masked, format="rgb24")
    output.time_base = frame.time_base
    output.pts = round((frame.pts * frame.time_base - origin) / frame.time_base)
    return output


def add_video(writer, frame, source, live=False, *, device="cpu", max_bitrate=None, preset="slow"):
    encoder = "h264_nvenc" if device == "cuda" else "libx264"
    hardware = getattr(getattr(frame, "format", None), "name", None) == "cuda"
    options = {}
    if hardware:
        import torch
        from vision_shield.media.cuda_frames import hwaccel

        options["hwaccel"] = hwaccel(torch.cuda.current_device())
    video = writer.add_stream(encoder, rate=source.average_rate or 25, **options)
    video.width, video.height = frame.width, frame.height
    if frame.width % 2 or frame.height % 2:
        raise ValueError("H.264 output requires even dimensions")
    video.pix_fmt = "cuda" if hardware else "yuv420p"
    if hardware:
        for name in ("colorspace", "color_range", "color_trc", "color_primaries"):
            setattr(video.codec_context, name, getattr(frame, name))
    video.time_base = frame.time_base
    video.codec_context.time_base = frame.time_base
    if encoder == "h264_nvenc":
        import torch
        video.bit_rate = 0
        video.options = {"preset": "p6", "tune": "ull" if live else "hq", "rc": "vbr", "cq": "19",
                         "gpu": str(torch.cuda.current_device()), "bf": "0" if live else "3"}
        if live:
            video.options["delay"] = "0"  # Release processed pictures even when the next live input stalls.
    else:
        video.options = ({"preset": "ultrafast", "tune": "zerolatency", "bf": "0"} if live
                         else {"preset": preset, "crf": "23"})
    if live:
        if max_bitrate is not None:
            video.options.update(maxrate=str(max_bitrate), bufsize=str(max_bitrate))
        # Bound join time without sending a bandwidth-heavy keyframe for every picture.
        video.codec_context.gop_size = max(1, round(float(source.average_rate or 25)))
    else:
        if source.bit_rate and source.bit_rate > 0:
            # 保留质量目标，以源平均码率的 115% 设两秒 VBV；不是文件大小硬上限。
            maximum = round(source.bit_rate * 1.15)
            video.options.update(maxrate=str(maximum), bufsize=str(maximum * 2))
    return video


def process_video(source: str | Path, target: str | Path, detector: "Detector", config: dict,
                  stop: Event, emit: Callable[[dict], None]) -> int:
    """Write complete MP4, preserving frame clocks and AAC packets; return frame count."""
    count, started = 0, time.monotonic()
    debug = config.get('debug', False)
    frame_seconds = encode_seconds = 0.0
    redactor = FrameRedactor(detector, mode=config.get("redaction_mode", "solid"),
                             detection_interval=config.get("detection_interval", 1), tracking=config.get("tracking", "template"), debug=debug)
    with ExitStack() as stack:
        reader = stack.enter_context(av.open(source))
        brand = reader.metadata.get("major_brand", "").lower().strip()
        if "mp4" not in reader.format.name.split(",") or brand.startswith(("qt", "3g", "mjp", "mj2")):
            raise ValueError("MP4 container required")
        input_video = check_streams(reader, config)
        if reader.duration and reader.duration / av.time_base > config["max_video_seconds"]:
            raise ValueError("Video duration exceeds limit")
        frames = None
        if (config.get("inference_device") == "cuda" and input_video.codec_context.pix_fmt in {"yuv420p", "yuvj420p"}
                and input_video.codec_context.colorspace in {0, 1, 2, 3, 5, 6}):
            from vision_shield.media.cuda_frames import CUDAFrames, hwaccel

            frames = CUDAFrames()
            reader = stack.enter_context(av.open(source, hwaccel=hwaccel(frames.device)))
            input_video = check_streams(reader, config)
        writer = stack.enter_context(av.open(target, "w", format="mp4"))
        audio = writer.add_stream_from_template(reader.streams.audio[0]) if reader.streams.audio else None
        video, pending_audio, pending_bytes, previous, first = None, [], 0, None, None
        delay = PlateLookahead(redactor) if frames and redactor.tracking == 'flow' else None
        # CPU only: one output thread owns every writer operation (audio and video), in source order.
        worker = None
        if config.get("cpu_output_thread", False) and not frames:
            worker = OutputWorker("file-output")
            stack.enter_context(abort_on_error(worker))

        def run(handle, value):
            if worker:
                worker.submit(handle, value)
            else:
                handle(value)

        def write_audio(packet):
            nonlocal pending_bytes
            if video is None:
                pending_audio.append(packet)
                pending_bytes += packet.size
                if pending_bytes > config["audio_buffer_bytes"]:
                    raise ValueError("Video starts after excessive audio prefix")
            else:
                writer.mux(packet)

        def write_output(output):
            nonlocal video, count, encode_seconds
            stage = time.monotonic() if debug else None
            if video is None:
                video = add_video(writer, output, input_video, device=config.get("inference_device", "cpu"),
                                  preset=config.get("file_encoder_preset") or "slow")
                for audio_packet in pending_audio:
                    writer.mux(audio_packet)
                pending_audio.clear()
            if (output.width, output.height) != (video.width, video.height):
                raise ValueError("Video dimensions changed")
            for encoded in video.encode(output):
                writer.mux(encoded)
            if debug:
                encode_seconds += time.monotonic() - stage
            count += 1
            emit({"video_decoder": "h264_nvdec" if frames else "h264",
                  "video_encoder": video.codec_context.name,
                  "stats": {"processed_frames": count, "dropped_frames": 0,
                            "elapsed_seconds": time.monotonic() - started},
                  **({"detection_stats": redactor.detection_stats.copy(),
                  "timings": dict(frame=frame_seconds, inference=redactor.inference_seconds,
                                  encode=encode_seconds, **redactor.candidate_timings, **snapshot(detector))} if debug else {})})

        for packet in reader.demux():
            if stop.is_set():
                raise InterruptedError("Processing cancelled")
            if packet.stream.type == "audio" and packet.dts is not None:
                packet.stream = audio
                run(write_audio, packet)
            elif packet.stream.type == "video":
                for frame in packet.decode():
                    check_dimensions(frame.width, frame.height, config)
                    moment = frame.pts * frame.time_base if frame.pts is not None else None
                    if moment is None or (previous is not None and moment <= previous):
                        raise ValueError("Invalid source frame clock")
                    if previous is not None and moment - first > config["max_video_seconds"]:
                        raise ValueError("Video duration exceeds limit")
                    if previous is None:
                        first = moment
                    previous = moment
                    stage = time.monotonic() if debug else None
                    outputs = (delay.push(frames.masked(frame, redactor, defer=True)) if delay else
                               [frames.masked(frame, redactor) if frames else masked_frame(frame, redactor)])
                    if debug:
                        frame_seconds += time.monotonic() - stage
                    for output in outputs:
                        run(write_output, output)
        if worker:
            worker.close()
            worker.raise_error()
        if delay:
            if stop.is_set():
                raise InterruptedError("Processing cancelled")
            stage = time.monotonic() if debug else None
            outputs = delay.flush()
            if debug:
                frame_seconds += time.monotonic() - stage
            for output in outputs:
                write_output(output)
        if not video or not count:
            raise ValueError("No valid video frames")
        stage = time.monotonic() if debug else None
        for packet in video.encode():
            writer.mux(packet)
    if debug:
        encode_seconds += time.monotonic() - stage
    emit({"video_decoder": "h264_nvdec" if frames else "h264",
          "video_encoder": video.codec_context.name,
          "stats": {"processed_frames": count, "dropped_frames": 0, "elapsed_seconds": time.monotonic() - started},
          **({"detection_stats": redactor.detection_stats.copy(),
          "timings": dict(frame=frame_seconds, inference=redactor.inference_seconds,
                          encode=encode_seconds, **redactor.candidate_timings, **snapshot(detector))} if debug else {})})
    return count
