"""CPU output thread: same frames, clocks and audio as the serial path; errors and cancellation surface."""

from fractions import Fraction
from threading import Event

import av
import numpy as np
import pytest

from vision_shield.config import Settings
from vision_shield.media.video import OutputWorker, process_video


def test_worker_keeps_order_and_surfaces_the_first_error():
    seen = []
    worker = OutputWorker("test")
    for value in range(20):
        worker.submit(seen.append, value)
    worker.close()
    assert seen == list(range(20))

    def fail(value):
        if value == 3:
            raise ValueError("boom")
        seen.append(value)

    seen.clear()
    worker = OutputWorker("test")
    with pytest.raises(ValueError, match="boom"):
        for value in range(50):
            worker.submit(fail, value)
        worker.close()
        worker.raise_error()
    worker.close(abort=True)
    assert seen == [0, 1, 2]


def test_abort_skips_queued_work_and_close_is_idempotent():
    seen = []
    worker = OutputWorker("test", depth=8)
    worker.abort = True
    for value in range(5):
        worker.submit(seen.append, value)
    worker.close(abort=True)
    worker.close()
    assert seen == []


class _Fixed:
    """Deterministic detector: one moving box per frame."""

    def __init__(self):
        self.calls = 0

    def detect(self, rgb):
        self.calls += 1
        x = 10 + (self.calls % 20)
        return [(x, 20, x + 40, 60)]


def _clip(path, frames=45, fps=15):
    with av.open(str(path), "w") as writer:
        video = writer.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = 192, 128, "yuv420p"
        audio = writer.add_stream("aac", rate=48000)
        audio.layout = "mono"
        samples = 0
        for index in range(frames):
            pixels = np.full((128, 192, 3), (index * 5) % 255, dtype=np.uint8)
            pixels[:, index % 192] = 255
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in video.encode(frame):
                writer.mux(packet)
            while samples < (index + 1) * 48000 // fps:
                tone = (np.sin(np.arange(samples, samples + 1024) / 20) * 8000).astype(np.int16)[None, :]
                chunk = av.AudioFrame.from_ndarray(tone, format="s16", layout="mono")
                chunk.sample_rate, chunk.pts = 48000, samples
                for packet in audio.encode(chunk):
                    writer.mux(packet)
                samples += 1024
        for stream in (video, audio):
            for packet in stream.encode():
                writer.mux(packet)


def _decode(path):
    with av.open(str(path)) as reader:
        video = [(frame.pts, frame.to_ndarray(format="rgb24")) for frame in reader.decode(video=0)]
    with av.open(str(path)) as reader:
        audio = [bytes(packet) for packet in reader.demux(audio=0) if packet.size]
    return video, audio


@pytest.mark.parametrize("interval,tracking", [(1, "template"), (3, "flow")])
def test_output_thread_produces_the_same_file(tmp_path, interval, tracking):
    source = tmp_path / "in.mp4"
    _clip(source)
    results = []
    for threaded in (False, True):
        config = Settings(_env_file=None, cpu_output_thread=threaded, file_encoder_preset="veryfast").model_dump()
        config.update(detection_interval=interval, tracking=tracking, redaction_mode="solid")
        target = tmp_path / f"out-{threaded}.mp4"
        count = process_video(str(source), str(target), _Fixed(), config, Event(), lambda event: None)
        results.append((count, *_decode(target)))
    (serial_count, serial_video, serial_audio), (thread_count, thread_video, thread_audio) = results
    assert serial_count == thread_count == 45
    assert [pts for pts, _ in serial_video] == [pts for pts, _ in thread_video]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(serial_video, thread_video, strict=True))
    assert serial_audio == thread_audio and len(serial_audio) > 0


def test_cancellation_with_output_thread_leaves_no_result(tmp_path):
    source = tmp_path / "in.mp4"
    _clip(source)
    stop = Event()
    events = []

    def emit(event):
        events.append(event)
        if len(events) == 5:
            stop.set()

    config = Settings(_env_file=None, cpu_output_thread=True).model_dump()
    config.update(detection_interval=1, tracking="template", redaction_mode="solid")
    with pytest.raises(InterruptedError):
        process_video(str(source), str(tmp_path / "out.mp4"), _Fixed(), config, stop, emit)
