"""One RTSP input, bounded FIFO backpressure, and one output mux owner."""

from collections import deque
from fractions import Fraction
from math import floor
import hashlib
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING

import av
import httpx

from vision_shield.media.video import (OutputWorker, abort_on_error, add_video, check_streams, check_dimensions,
                                       masked_frame)
from vision_shield.media.stream_metrics import StreamMetrics, vcl_digest
from vision_shield.media.attempts import failure_details
from vision_shield.media.plate_lookahead import PlateLookahead
from vision_shield.media.stream_pacing import StreamPacer
from vision_shield.redaction import FrameRedactor
from vision_shield.detection.timing import measure, snapshot
if TYPE_CHECKING:
    from vision_shield.detection import Detector


class StreamCleanupError(OSError):
    """A timed-out input reader requires process reclamation before reuse."""


def stream_output_worker(config, cuda_device=None):
    """Optional output thread: encode + pacing + mux of frame N overlap detection of frame N+1.

    CPU path: cpu_output_thread. GPU path: gpu_output_thread. NVENC is opened with current_ctx=1, so the GPU
    thread first makes the same CUDA device current; only finished NV12 surfaces that own their memory
    (masked_planes allocates them, DLPack keeps them alive) are queued, at most two at a time.
    """
    if config.get("inference_device", "cpu") != "cuda":
        return OutputWorker("stream-output") if config.get("cpu_output_thread", False) else None
    if not config.get("gpu_output_thread", False):
        return None
    import torch

    return OutputWorker("stream-output-gpu", depth=2, init=lambda: torch.cuda.set_device(cuda_device))


class LiveAVClock:
    """在有序读包线程修复两轨时钟，避免原始回退时间阻塞音视频配对。"""

    def __init__(self, video=None, audio=None):
        self.audio_time = self.audio_source = self.audio_duration = self.audio_step = None
        self.video_time = self.video_source = self.video_step = None
        self.audio_regressed = self.video_regressed = False
        self.audio_offset = 0
        self.audio_codec = audio.codec_context if audio else None
        self._aac_duration = None
        self.recovered_audio_packets = self.unanchored_audio_packets = 0
        rate = getattr(video, "average_rate", None)
        self.video_interval = 1 / rate if rate and rate > 0 else None

    def audio_packet(self, packet):
        """按可靠包间隔恢复音频时钟，保持压缩内容及 PTS/DTS 相对关系。"""
        missing = packet.pts is None and packet.dts is None
        aac = getattr(self.audio_codec, "name", None) == "aac"
        if packet.time_base is None or (packet.pts is None or packet.dts is None) and not (missing and aac):
            raise BufferError("Invalid audio clock")
        if missing and self.audio_source is None:
            self.unanchored_audio_packets += 1
            return False
        if missing:
            if not self.audio_duration:
                raise BufferError("Cannot recover AAC clock without a sample interval")
            source = self.audio_source + self.audio_duration
            packet.pts = packet.dts = round(source / packet.time_base)
            self.recovered_audio_packets += 1
        else:
            source = packet.dts * packet.time_base
        duration = (packet.duration or 0) * packet.time_base
        rate = getattr(self.audio_codec, "sample_rate", 0)
        samples = getattr(self.audio_codec, "frame_size", 0)
        channels = getattr(self.audio_codec, "channels", 0)
        # RTMP 时基只有毫秒；从真实采样数保留小数，避免每包取整逐渐累积音画偏移。
        if rate and samples:
            duration = Fraction(samples, rate)
        elif aac and not duration:
            if self._aac_duration is None:
                # RTP's later aggregated AUs have no clocks; calibrate their interval from a real AU.
                decoder = av.CodecContext.create("aac", "r")
                decoder.extradata = self.audio_codec.extradata
                decoded = decoder.decode(av.Packet(bytes(packet)))
                if len(decoded) != 1 or not decoded[0].samples or not decoded[0].sample_rate:
                    raise BufferError("Cannot determine AAC sample interval")
                self._aac_duration = Fraction(decoded[0].samples, decoded[0].sample_rate)
            duration = self._aac_duration
        elif rate and channels and self.audio_codec.name in {"pcm_alaw", "pcm_mulaw"}:
            duration = Fraction(packet.size, rate * channels)
        if self.audio_source is not None and source > self.audio_source and not self.audio_regressed:
            self.audio_step = source - self.audio_source
        self.audio_regressed = self.audio_source is not None and source <= self.audio_source
        moment = source
        if self.audio_time is not None and source <= self.audio_time:
            step = self.audio_duration or duration or self.audio_step
            if step is None or step <= 0:
                raise BufferError("Cannot repair audio clock without a packet interval")
            moment = self.audio_time + step
            corrected = max(round(moment / packet.time_base),
                            floor(self.audio_time / packet.time_base) + 1)
            packet.pts += corrected - packet.dts
            packet.dts = corrected
        self.audio_time = moment
        self.audio_offset = self.audio_time - source
        self.audio_source = source
        self.audio_duration = duration or self.audio_step

    def video_frame(self, frame):
        """视频回退时参考音频修复偏移，孤立坏 PTS 恢复后不积累音画偏移。"""
        source = frame.pts * frame.time_base
        if self.video_source is not None and source > self.video_source and not self.video_regressed:
            self.video_step = source - self.video_source
        self.video_regressed = self.video_source is not None and source <= self.video_source
        self.video_source = source
        moment = source
        if self.video_time is not None and source <= self.video_time:
            moment = source + self.audio_offset
            if moment <= self.video_time:
                duration = getattr(frame, "duration", 0) * frame.time_base
                if self.video_interval and (not duration or abs(duration - self.video_interval) < frame.time_base):
                    duration = self.video_interval
                step = duration or self.video_step
                if step is None or step <= 0:
                    raise BufferError("Cannot repair clock without a frame interval")
                moment = self.video_time + step
            frame.pts = max(round(moment / frame.time_base), floor(self.video_time / frame.time_base) + 1)
        self.video_time = moment
        return frame.pts * frame.time_base != source


INPUT_WAIT_TIMEOUT = object()




class StreamBuffer:
    def __init__(self, frame_limit, audio_seconds, audio_bytes, stop):
        self.frame_limit, self.audio_seconds, self.audio_limit = frame_limit, audio_seconds, audio_bytes
        self.stop, self.condition = stop, threading.Condition()
        self.frames, self.audio = deque(), deque()
        self.received, self.last_received, self.input_frames = deque(), None, 0
        self.last_decoded = None
        self.last_source_pts, self.last_timestamp_repaired = None, False
        self.audio_size, self.dropped = 0, 0
        self.eof, self.error, self.input_video, self.input_audio = False, None, None, None
        self.av_clock = None
        self.failure = None
        self.trace, self.trace_ids, self.last_trace_id = None, deque(), None

    def frame(self, value, received_at=None, *, source_pts=None, timestamp_repaired=False, decoded_at=None, trace_id=None):
        with self.condition:
            self.input_frames += 1
            # Some RTSP sources omit the first PTS; never publish or invent its clock.
            if value.pts is None or value.time_base is None:
                self.dropped += 1
                return
            blocked = len(self.frames) == self.frame_limit and not self.stop.is_set()
            if blocked and self.trace:
                self.trace.fifo_full(trace_id, len(self.frames))
            try:
                while len(self.frames) == self.frame_limit and not self.stop.is_set():
                    with self.trace.span('wait:source-condition') if self.trace else nullcontext():
                        self.condition.wait(0.2)
            finally:
                if blocked and self.trace:
                    self.trace.fifo_unblocked(trace_id)
            if self.stop.is_set():
                return
            self.frames.append(value)
            self.received.append((received_at, source_pts, timestamp_repaired, decoded_at))
            if self.trace:
                self.trace_ids.append(trace_id)
                self.trace.fifo(trace_id, 'enqueued', len(self.frames), self.frame_limit)
            self.condition.notify()

    def audio_packet(self, packet):
        with self.condition:
            if packet.pts is None or packet.time_base is None:
                raise BufferError("Invalid audio clock")
            start = self.audio[0].pts * self.audio[0].time_base if self.audio else packet.pts * packet.time_base
            if self.audio_size + packet.size > self.audio_limit or packet.pts * packet.time_base - start > self.audio_seconds:
                raise BufferError("Audio backlog exceeded limit")
            self.audio.append(packet)
            self.audio_size += packet.size
            self.condition.notify()

    def take(self, timeout=None, check=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.condition:
            while not self.frames and not self.eof and not self.error and not self.stop.is_set():
                if check:
                    check()  # an output-thread failure must surface even when no further input arrives
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return INPUT_WAIT_TIMEOUT
                with self.trace.span('wait:input-condition') if self.trace else nullcontext():
                    self.condition.wait(.2 if remaining is None else min(.2, remaining))
            if self.error:
                raise self.error
            if self.stop.is_set() or not self.frames:
                return None
            frame = self.frames.popleft()
            self.last_received, self.last_source_pts, self.last_timestamp_repaired, self.last_decoded = self.received.popleft()
            if self.trace:
                self.last_trace_id = self.trace_ids.popleft()
                self.trace.fifo(self.last_trace_id, 'dequeued', len(self.frames), self.frame_limit)
            self.condition.notify()
            if frame.pts is None or frame.time_base is None:
                raise BufferError("Invalid video clock")
            moment = frame.pts * frame.time_base
            audio = []
            while self.audio and self.audio[0].pts * self.audio[0].time_base <= moment:
                packet = self.audio.popleft()
                self.audio_size -= packet.size
                audio.append(packet)
            return frame, audio


def process_stream(source: str, target: str, detector: "Detector", config: dict,
                   stop: threading.Event, emit: Callable[[dict], None]) -> None:
    """Read RTSP/RTMP and publish RTSP/RTMP; emit only processed frames and bounded stats."""
    protocol = httpx.URL(target).scheme
    if protocol not in {"rtsp", "rtmp"}:
        raise ValueError("Unsupported output protocol")
    buffer = StreamBuffer(config["frame_buffer_size"], config["audio_buffer_seconds"], config["audio_buffer_bytes"], stop)
    writer_done = threading.Event()
    debug = config.get('debug', False)
    audio_enabled = config.get("audio_enabled", True)
    metrics = StreamMetrics(started=config.get('stream_started_monotonic'), debug=debug)
    interval = config.get('detection_interval', 3)
    redactor = FrameRedactor(detector, mode=config.get("redaction_mode", "solid"),
                               detection_interval=interval,
                               tracking=config.get('tracking', 'flow' if interval == 3 else 'template'), debug=debug)
    diagnostics = None
    if debug and config.get('stream_diagnostics', True):
        from vision_shield.media.live_diagnostics import LiveDiagnostics

        diagnostics = LiveDiagnostics(detector, dict(config, detection_interval=interval, tracking=redactor.tracking),
                                      metrics.attempt_id)
    trace = diagnostics.e0 if diagnostics else None
    buffer.trace = trace
    if trace:
        trace.event('media_attempt_enter', worker_attempt_started=config.get('stream_started_monotonic'))
    frames = None
    cuda_device = None
    if config.get("inference_device") == "cuda":
        import torch

        cuda_device = torch.cuda.current_device()

    def read_source():
        nonlocal frames
        source_reader = None
        phase = "source_initialize"
        try:
            hardware = {}
            if cuda_device is not None:
                from vision_shield.media.cuda_frames import CUDAFrames, hwaccel

                # Establish the current CUDA context in the thread that opens NVDEC.
                torch.cuda.set_device(cuda_device)
                frames = CUDAFrames()
                hardware["hwaccel"] = hwaccel(frames.device)
            # RTSP SDP 已提供编码参数；按声音开关协商音轨，避免长时间探测造成音频突发。
            phase = "source_open"
            if trace:
                trace.event('source_open_started')
            options = {"rtsp_transport": "tcp", "analyzeduration": "100000", "probesize": "32768",
                       "allowed_media_types": "video+audio" if audio_enabled else "video"}
            if httpx.URL(source).scheme == "rtmp":
                original = httpx.URL(config.get("source_url") or source)
                options = {"rtmp_tcurl": str(original.copy_with(path=original.path.rsplit("/", 1)[0],
                           query=None, username="", password="")),
                           "rw_timeout": str(round(config["rtsp_read_timeout"] * 1_000_000))}
            # PyAV 默认关闭回调会丢失协议错误；仅打开来源时保留 ERROR 证据，不启用逐帧日志。
            if debug:
                log_level = av.logging.get_level()
                try:
                    av.logging.set_level(av.logging.PANIC)
                    with av.logging.Capture():
                        source_reader = av.open(source, options=options,
                                                timeout=(config["rtsp_connect_timeout"], config["rtsp_read_timeout"]), **hardware)
                finally:
                    av.logging.set_level(log_level)
            else:
                source_reader = av.open(source, options=options,
                                        timeout=(config["rtsp_connect_timeout"], config["rtsp_read_timeout"]), **hardware)
            phase = "source_validate"
            if trace:
                trace.event('source_open_completed')
            video = check_streams(source_reader, config, audio_codecs=("aac", "pcm_alaw", "pcm_mulaw"),
                                  audio_enabled=audio_enabled)
            with buffer.condition:
                buffer.input_video = video
                buffer.input_audio = source_reader.streams.audio[0] if audio_enabled and source_reader.streams.audio else None
            av_clock = LiveAVClock(video, buffer.input_audio) if buffer.input_audio else None
            buffer.av_clock = av_clock
            if trace:
                trace.event('source_validated', video_time_base=str(getattr(video, 'time_base', None)),
                    video_average_rate=str(getattr(video, 'average_rate', None)),
                    audio_time_base=str(getattr(buffer.input_audio, 'time_base', None)),
                    audio_sample_rate=getattr(getattr(buffer.input_audio, 'codec_context', None), 'sample_rate', None))
            received = {}
            # 静音任务只读取视频，不让音频时钟和缓冲阻止视频时间戳修复。
            packets = iter(source_reader.demux() if audio_enabled else source_reader.demux(video=0))
            while True:
                try:
                    phase = "source_read"
                    with measure(redactor, "source-read"):
                        packet = next(packets)
                except StopIteration:
                    if trace:
                        trace.event('demux_eof')
                    break
                if stop.is_set():
                    break
                if packet.stream.type == "video":
                    packet_clock = trace.media_clock(packet) if trace else None
                    if trace:
                        trace.video_packet(packet_clock, vcl_sha256=vcl_digest(bytes(packet))
                                           if isinstance(packet, av.Packet) else None)
                    if trace and getattr(packet, 'size', None) == 0:
                        trace.event('decoder_drain_packet')
                    if debug and packet.pts is not None and packet.time_base is not None:
                        received.setdefault(packet.pts * packet.time_base, time.monotonic())
                        if len(received) > 256:
                            del received[next(iter(received))]
                    phase = "source_decode"
                    with measure(redactor, "source-decode"):
                        decoded = packet.decode()
                    decoded_at = time.monotonic() if debug else None
                    for frame in decoded:
                        check_dimensions(frame.width, frame.height, config)
                        moment = frame.pts * frame.time_base if frame.pts is not None and frame.time_base is not None else None
                        received_at = received.pop(moment, None)
                        trace_id = trace.frame_start(frame, received_at, decoded_at=decoded_at,
                                                     packet_clock=packet_clock) if trace else None
                        phase = "input_clock"
                        try:
                            repaired = av_clock.video_frame(frame) if av_clock and moment is not None else False
                        finally:
                            if trace:
                                trace.video_clock(trace_id, 'input_clock', frame)
                        phase = "input_buffer"
                        with measure(redactor, "source-backpressure"):
                            buffer.frame(frame, received_at, source_pts=moment, timestamp_repaired=repaired,
                                         decoded_at=decoded_at, trace_id=trace_id)
                elif audio_enabled and packet.stream.type == "audio" and packet.size:
                    raw_audio_clock = trace.media_clock(packet) if trace else None
                    phase = "input_audio_clock"
                    try:
                        accepted = av_clock is None or av_clock.audio_packet(packet) is not False
                    finally:
                        if trace:
                            trace.audio_clock(raw_audio_clock, trace.media_clock(packet),
                                              sha256=hashlib.sha256(bytes(packet)).hexdigest()
                                              if isinstance(packet, av.Packet) else None)
                    phase = "input_audio_buffer"
                    if not accepted:
                        continue
                    buffer.audio_packet(packet)
        except Exception as error:
            if trace:
                trace.event('source_error', phase=phase, error_type=type(error).__name__,
                            errno=getattr(error, 'errno', None))
            with buffer.condition:
                buffer.error = error
                buffer.failure = failure_details(error, phase, debug=debug)
        finally:
            with buffer.condition:
                buffer.eof = True
                buffer.condition.notify()
            if trace:
                trace.event('reader_eof_set')
            # Output stream templates still refer to this container during mux setup.
            writer_done.wait()
            if source_reader:
                source_reader.close()
            if trace:
                trace.event('source_closed')

    reader = threading.Thread(target=read_source, daemon=True)
    reader.start()
    output_worker = stream_output_worker(config, cuda_device)
    count, origin, previous = 0, None, None
    previous_source, step, clock_offset = None, None, 0
    started = time.monotonic()
    last_output_report = None
    frame_seconds = encode_seconds = pacing_seconds = 0.0
    video, last_stats, failed_frames, processing = None, None, 0, False
    delay = None
    pacer = StreamPacer(stop)
    pacer.observer = trace.pacing if trace else None
    phase, ending = "publish_open", None

    def report(force=False):
        nonlocal last_stats
        now = time.monotonic()
        if not force and last_stats is not None and now - last_stats < 1:
            return
        with buffer.condition:
            dropped = buffer.dropped
            audio_stats = {key: getattr(buffer.av_clock, key, 0)
                           for key in ("recovered_audio_packets", "unanchored_audio_packets")}
            stream_stats = dict(input_frames=buffer.input_frames, queue_frames=len(buffer.frames),
                               **(dict(lookahead_frames=len(delay.pending)) if delay else {}),
                               **(dict(input_width=buffer.input_video.width, input_height=buffer.input_video.height)
                                  if buffer.input_video else {}),
                               audio_queue_bytes=buffer.audio_size, failed_frames=failed_frames,
                               protected_frames=0, **metrics.snapshot()) if debug else None
        if diagnostics:
            live = diagnostics.snapshot()
            with buffer.condition:
                oldest = buffer.received[0][0] if buffer.received else None
            live['oldest_input_age_seconds'] = None if oldest is None else max(0, now - oldest)
            live['oldest_lookahead_wait_seconds'] = (max(0, now - (delay.pending[0].deadline - .75))
                if delay and delay.pending and delay.pending[0].deadline is not None else None)
            emit({'device_profile': live})
        emit({**({"stream_end": ending} if force and ending else {}),
              **({"video_decoder": "h264_nvdec" if frames else "h264",
                  "video_encoder": video.codec_context.name} if video else {}),
              "stats": {"processed_frames": count, "dropped_frames": dropped,
                        "elapsed_seconds": now - started, **audio_stats, **({"stream": stream_stats} if debug else {})},
              **({"detection_stats": redactor.detection_stats.copy(),
              "timings": dict(frame=frame_seconds, inference=redactor.inference_seconds,
                              encode=encode_seconds, **{'output-pacing': pacing_seconds},
                              **redactor.candidate_timings, **snapshot(detector))} if debug else {})})
        last_stats = now

    def on_output_thread():
        return output_worker is not None and threading.current_thread() is output_worker.thread

    def set_phase(value):
        # The output thread keeps its own phase so a failure is reported where it happened, and it never
        # overwrites the phase of the frame the main thread is processing at the same time.
        nonlocal phase
        if on_output_thread():
            output_worker.phase = value
        else:
            phase = value

    def mux_video(packet):
        nonlocal failed_frames, processing, ending, pacing_seconds
        # Capture the encoder clock before mux rescales it (notably FLV milliseconds).
        moment = packet.pts * packet.time_base if packet.pts is not None and packet.time_base is not None else None
        encoded_bytes = packet.size if debug else None
        encoded_vcl_sha256 = vcl_digest(bytes(packet)) if debug else None
        submitted = metrics.pending.get(moment) if diagnostics else None
        packet_source_pts = submitted[1] if submitted else None
        if trace:
            trace.packet_clock = trace.media_clock(packet)
            if moment in trace.encoder:
                trace.encoder[moment]['encoded_vcl_sha256'] = encoded_vcl_sha256
        if delay and config.get('stream_output_pacing', True) and moment is not None:
            set_phase('output_pacing')
            waiting = time.monotonic() if debug else None
            with diagnostics.operation('output-pacing', packet_source_pts) if diagnostics else nullcontext():
                allowed = pacer.wait(moment)
            if debug:
                pacing_seconds += time.monotonic() - waiting
            if not allowed:
                return False
        try:
            if trace:
                trace.update_frame(trace.encoder.get(moment, {}).get('frame_id'),
                                   mux_started_monotonic=time.monotonic(), encoded_vcl_sha256=encoded_vcl_sha256)
            with diagnostics.operation('video-mux', packet_source_pts) if diagnostics else nullcontext():
                writer.mux(packet)
                if flush_mux:
                    flush_mux()
        except Exception as error:
            if on_output_thread():
                # Counted and reported by the main thread when the worker error surfaces there.
                output_worker.phase = "publish_write"
            else:
                failed_frames += 1
                processing = False
                ending = failure_details(error, "publish_write", debug=debug)
            raise
        written_at = time.monotonic() if debug else None
        metrics.written(moment, written_at, encoded_bytes=encoded_bytes, encoded_vcl_sha256=encoded_vcl_sha256)
        if trace:
            first = trace.first_output is None
            trace.written(moment, written_at)
            if first and trace.first_output is not None:
                trace.event('first_video_mux_completed', mux_monotonic=written_at)
        return True

    def mux_audio(packet, source_moment, normalized_input=None):
        record = trace.audio_publish(normalized_input, trace.media_clock(packet), origin, transcode_audio) if trace else None
        with diagnostics.operation('audio-mux', source_moment) if diagnostics else nullcontext():
            writer.mux(packet)
        if trace:
            trace.audio_accepted(record)

    def write_output(sample):
        nonlocal video, audio, transcode_audio, processing, count, last_output_report, encode_seconds
        output, packets, received_at, source_moment, moment, repaired, decoded_at, processing_at, trace_id = sample
        # `processing` marks the main thread's current frame for failure accounting; the output thread leaves it.
        if output_worker is None:
            processing = True
        output.pts = round((moment - origin) / output.time_base)
        stage = time.monotonic() if debug else None
        pacing_before = pacing_seconds
        if video is None:
            set_phase("encoder_initialize")
            video_options = dict(live=True, device=config.get("inference_device", "cpu"))
            if config.get("max_bitrate") is not None:
                video_options["max_bitrate"] = config["max_bitrate"]
            video = add_video(writer, output, buffer.input_video, **video_options)
            if buffer.input_audio:
                transcode_audio = protocol == "rtmp" and buffer.input_audio.codec_context.name != "aac"
                if transcode_audio:
                    audio = writer.add_stream("aac", rate=48000)
                    audio.layout = "mono" if buffer.input_audio.codec_context.channels == 1 else "stereo"
                else:
                    audio = writer.add_stream_from_template(buffer.input_audio)
        if (output.width, output.height) != (video.width, video.height):
            raise BufferError("Stream dimensions changed")
        with trace.span('op:audio-process') if trace else nullcontext():
            for packet in packets:
                set_phase("audio_process")
                normalized_audio_clock = trace.media_clock(packet) if trace else None
                packet.pts -= round(origin / packet.time_base)
                packet.dts -= round(origin / packet.time_base)
                if transcode_audio:
                    for frame in packet.decode():
                        for encoded in audio.encode(frame):
                            mux_audio(encoded, source_moment, normalized_audio_clock)
                else:
                    packet.stream = audio
                    mux_audio(packet, source_moment, normalized_audio_clock)
        published = False
        set_phase("video_encode")
        metrics.submit(output, received_at, source_moment, timeline_pts=moment, timestamp_repaired=repaired,
                       decoded_at=decoded_at, processing_at=processing_at)
        if trace:
            trace.encode_context(output.pts * output.time_base, trace_id,
                                 encoder_frame_clock=trace.media_clock(output), origin=str(origin))
            trace.update_frame(trace_id, encode_started_monotonic=time.monotonic())
        with diagnostics.operation('video-encode', source_moment) if diagnostics else nullcontext():
            encoded = video.encode(output)
        if trace:
            trace.update_frame(trace_id, encode_completed_monotonic=time.monotonic())
        for packet in encoded:
            published = mux_video(packet) or published
        if debug:
            encode_seconds += time.monotonic() - stage - (pacing_seconds - pacing_before)
        # 只有视频包实际写入成功才证明输出；合并到至多每五秒一次。
        if published and (last_output_report is None or time.monotonic() - last_output_report >= 5):
            emit({"output": True, "output_monotonic": time.monotonic(), "ready": True})
            last_output_report = time.monotonic()
        count += 1
        if output_worker is None:
            processing = False

    def release(operation, kind='lookahead-expire', source_pts=None):
        nonlocal frame_seconds, phase, processing
        phase, processing = 'frame_process', True
        stage = time.monotonic() if debug else None
        with diagnostics.operation(kind, source_pts) if diagnostics else nullcontext():
            ready = operation()
        if debug:
            frame_seconds += time.monotonic() - stage
        processing = False
        for output in ready:
            if output_worker:
                output_worker.submit(write_output, output)
            else:
                write_output(output)

    try:
        if trace:
            trace.event('publish_open_started')
        # Compressed source PTS can keep 100 ms of media in the mux queue for seconds of wall time.
        # LATM sends each unchanged AAC AU immediately, including the last one before teardown.
        options = {"rtsp_transport": "tcp", "max_interleave_delta": "1", "rtpflags": "latm"}
        if protocol == "rtmp":
            original = httpx.URL(config.get("publish_url") or target)
            # DNS 固定到授权 IP，RTMP tcUrl 仍保留平台用于虚拟主机路由的原域名。
            options = {"rtmp_tcurl": str(original.copy_with(path=original.path.rsplit("/", 1)[0],
                       query=None, username="", password="")),
                       "rw_timeout": str(round(config["rtsp_read_timeout"] * 1_000_000))}
        if diagnostics:
            diagnostics.runtime['output_mux_options'] = {key:value for key,value in options.items()
                if key in ('rtsp_transport', 'max_interleave_delta', 'flush_packets', 'rtpflags')}
            if trace:
                from vision_shield.media.stream_e0 import runtime_fingerprint
                trace.runtime_fingerprint = runtime_fingerprint(diagnostics.runtime)
        with av.open(target, "w", format="flv" if protocol == "rtmp" else "rtsp", options=options,
                     timeout=(config["rtsp_connect_timeout"], config["rtsp_read_timeout"])) as writer, \
                abort_on_error(output_worker):
            flush_mux = getattr(writer, 'flush_mux', None) if protocol == 'rtsp' else None
            if diagnostics:
                diagnostics.runtime['output_mux_options']['flush_mux'] = bool(flush_mux)
                if trace:
                    trace.runtime_fingerprint = runtime_fingerprint(diagnostics.runtime)
            if trace:
                trace.event('publish_open_completed')
            video, audio = None, None
            transcode_audio = False
            while True:
                if stop.is_set():
                    break
                if delay:
                    release(delay.expire)
                phase = 'input_wait'
                try:
                    with trace.span('op:input-wait') if trace else nullcontext():
                        sample = buffer.take(timeout=delay.wait_seconds() if delay else None,
                                             check=output_worker.raise_error if output_worker else None)
                except Exception as error:
                    # Pending lookahead frames cannot be written by an output thread that already failed.
                    if delay and not (output_worker and error is output_worker.error):
                        release(lambda: delay.flush(reason='input-error'), 'lookahead-flush')
                    raise
                if sample is INPUT_WAIT_TIMEOUT:
                    report()
                    continue
                if sample is None:
                    break
                processing_at = time.monotonic() if debug else None
                frame, packets = sample
                processing = True
                phase = "input_clock"
                input_moment = frame.pts * frame.time_base
                source_moment = buffer.last_source_pts if buffer.last_source_pts is not None else input_moment
                if previous_source is not None and source_moment > previous_source:
                    step = source_moment - previous_source
                previous_source = source_moment
                frame.pts = round((input_moment + clock_offset) / frame.time_base)
                moment = frame.pts * frame.time_base
                regressed = previous is not None and moment <= previous
                repaired = buffer.last_timestamp_repaired or regressed
                if regressed:
                    if buffer.input_audio:
                        raise BufferError("Invalid normalized audiovisual clock")
                    duration = getattr(frame, "duration", 0) * frame.time_base or step
                    if duration is None or duration <= 0:
                        raise BufferError("Cannot repair clock without a frame interval")
                    # Keep independent pictures; retain the resulting offset until the next discontinuity.
                    frame.pts = floor(previous / frame.time_base) + max(1, round(duration / frame.time_base))
                    moment = frame.pts * frame.time_base
                    clock_offset = moment - source_moment
                previous = moment
                if origin is None:
                    origin = moment
                trace_id = buffer.last_trace_id
                if trace:
                    trace.video_clock(trace_id, 'normalized_clock', frame)
                    trace.update_frame(trace_id, processing_started_monotonic=processing_at,
                                       timestamp_repaired=repaired, origin=str(origin))
                stage = time.monotonic() if debug else None
                phase = "frame_process"
                metadata = (packets, buffer.last_received, source_moment, moment, repaired,
                            buffer.last_decoded, processing_at, trace_id)
                if frames and redactor.tracking == 'flow':
                    if delay is None:
                        delay = PlateLookahead(redactor)
                        delay.trace = trace
                    with diagnostics.operation('process', source_moment) if diagnostics else nullcontext():
                        pending = frames.masked(frame, redactor, defer=True)
                    if trace:
                        trace.update_frame(trace_id, process_completed_monotonic=time.monotonic())
                    render = pending.render
                    def traced_render(extra, render=render, metadata=metadata,
                                      frame_sequence=diagnostics.frame_sequence if diagnostics else None):
                        if trace:
                            trace.update_frame(metadata[-1], render_started_monotonic=time.monotonic())
                        with (diagnostics.operation('render', metadata[2], frame_sequence=frame_sequence)
                              if diagnostics else nullcontext()):
                            output = render(extra)
                        if trace:
                            trace.update_frame(metadata[-1], render_completed_monotonic=time.monotonic())
                        return (output, *metadata)
                    pending.render = traced_render
                    pending.trace_id = trace_id
                    # Leave one input-frame interval plus jitter beyond the half-second media window.
                    pending.deadline = time.monotonic() + .75
                    if debug:
                        frame_seconds += time.monotonic() - stage
                    release(lambda: delay.push(pending), 'lookahead-push', source_moment)
                else:
                    with diagnostics.operation('process', source_moment) if diagnostics else nullcontext():
                        output = frames.masked(frame, redactor) if frames else masked_frame(frame, redactor, origin)
                    if trace:
                        completed_at = time.monotonic()
                        trace.update_frame(trace_id, process_completed_monotonic=completed_at,
                                           render_completed_monotonic=completed_at)
                    if debug:
                        frame_seconds += time.monotonic() - stage
                    if output_worker:
                        output_worker.submit(write_output, (output, *metadata))
                    else:
                        write_output((output, *metadata))
                processing = False
                with trace.span('op:report') if trace else nullcontext():
                    report()
                if stop.is_set():
                    break
            if delay:
                if stop.is_set():
                    if trace:
                        for pending in delay.pending:
                            trace.update_frame(pending.trace_id, release_reason='stop-without-render')
                    delay.pending.clear()
                else:
                    # Lookahead frames released at EOF still go through the output thread, so flush first.
                    release(lambda: delay.flush(reason='eof'), 'lookahead-flush')
            if output_worker:
                # Every queued frame is written before the encoder flush; a write error surfaces here.
                output_worker.close()
                output_worker.raise_error()
            if video:
                phase = "encoder_flush"
                if trace:
                    trace.event('encoder_flush_started')
                with trace.span('op:encoder-flush') if trace else nullcontext():
                    final_packets = video.encode()
                for packet in final_packets:
                    mux_video(packet)
                if trace:
                    trace.event('encoder_flush_completed')
            if transcode_audio:
                phase = "audio_flush"
                for packet in audio.encode():
                    mux_audio(packet, None)
            phase = "publish_close"
            if trace:
                trace.event('publish_close_started')
        if trace:
            trace.event('publish_close_completed')
    except Exception as error:
        worker_error = output_worker is not None and error is output_worker.error
        # A worker error means the frame it was writing failed; the main thread's own frame is not double counted.
        failed_frames += 1 if worker_error else int(processing)
        if ending is None:
            if worker_error:
                ending = failure_details(error, output_worker.phase, debug=debug)
            else:
                ending = buffer.failure if error is buffer.error else failure_details(error, phase, debug=debug)
        raise
    finally:
        if output_worker:
            # Never leave the output thread using a container that the with-block has closed.
            output_worker.close(abort=True)
        if ending is None:
            ending = dict(reason="stop_requested" if stop.is_set() else "source_eof", phase="source_read")
        if trace:
            trace.event('media_ending', reason=ending['reason'], phase=ending['phase'])
        if debug:
            ending.update(attempt_id=metrics.attempt_id, ended_monotonic=time.monotonic())
        stop.set()
        writer_done.set()
        with trace.span('op:reader-join') if trace else nullcontext():
            reader.join(timeout=config["rtsp_read_timeout"] + 1)
        if trace:
            trace.event('reader_join_completed', alive=reader.is_alive())
            trace.finish()
            ending['e0'] = trace.summary()
        report(force=True)
        if diagnostics:
            diagnostics.close()
        if reader.is_alive():
            raise StreamCleanupError("Source reader did not stop")
