"""An output-thread failure surfaces while the input stays connected and silent (no later frame to trip over it)."""

from fractions import Fraction
import threading
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest

from vision_shield.config import Settings
from vision_shield.media import streams
from vision_shield.media.plate_lookahead import PendingMask
from vision_shield.media.streams import INPUT_WAIT_TIMEOUT, StreamBuffer


def test_input_wait_reports_a_failure_raised_while_it_waits():
    buffer = StreamBuffer(2, 1, 1024, threading.Event())
    failure = []

    def check():
        if failure:
            raise failure[0]

    assert buffer.take(timeout=0, check=check) is INPUT_WAIT_TIMEOUT
    timer = threading.Timer(.05, failure.append, [RuntimeError("write failed")])
    timer.start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="write failed"):
        buffer.take(check=check)
    timer.join()
    assert time.monotonic() - started < 2
    # A frame that is already queued is still handed over; submit() reports the failure for that case.
    frame = SimpleNamespace(pts=0, time_base=Fraction(1, 25))
    buffer.frame(frame)
    assert buffer.take(check=check) == (frame, [])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_failed_last_frame_ends_a_stalled_stream(monkeypatch, device):
    """CPU_OUTPUT_THREAD and GPU_OUTPUT_THREAD (with lookahead): the last submitted frame fails to mux."""
    source_video = SimpleNamespace(type="video", width=64, height=48, average_rate=None,
                                   codec_context=SimpleNamespace(name="h264"))
    frames = [SimpleNamespace(width=64, height=48, pts=900000 + 3600 * i, time_base=Fraction(1, 90000))
              for i in range(3)]
    stop, closed = threading.Event(), threading.Event()
    woken, written, failed_at = [], [], []

    class Reader:
        streams = SimpleNamespace(video=[source_video], audio=[])

        def demux(self, **kwargs):
            for frame in frames:
                yield SimpleNamespace(stream=source_video, pts=frame.pts, time_base=frame.time_base,
                                      decode=lambda frame=frame: [frame])
            # The connection stays up without another packet; only the task teardown ends the read.
            woken.append(stop.wait(6))

        def close(self):
            closed.set()

    class Writer:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def mux(self, packet):
            if packet.pts == 7200:
                failed_at.append(time.monotonic())
                raise RuntimeError("mux failed")
            written.append(packet.pts)

    def encode(frame=None):
        if frame is None:
            return []
        packet = av.Packet(b'\x00\x00\x00\x01\x65picture')
        packet.pts, packet.time_base = frame.pts, frame.time_base
        return [packet]

    output_video = SimpleNamespace(width=64, height=48, encode=encode, codec_context=SimpleNamespace(name="h264"))
    monkeypatch.setattr(streams.av, "open", lambda url, *args, **kwargs: Reader()
                        if url == "rtsp://camera/input" else Writer())
    monkeypatch.setattr(streams, "add_video", lambda *args, **kwargs: output_video)
    monkeypatch.setattr(streams, "masked_frame", lambda frame, redactor, origin: SimpleNamespace(**vars(frame)))
    config = {**Settings(_env_file=None, debug=True).model_dump(), "inference_device": device,
              "cpu_output_thread": device == "cpu", "gpu_output_thread": device == "cuda"}
    if device == "cuda":
        torch = pytest.importorskip("torch")
        from vision_shield.media import cuda_frames

        class DeviceFrames:
            device = 0

            def masked(self, frame, redactor, *, defer=False):
                output = SimpleNamespace(**vars(frame))
                return PendingMask(float(frame.pts * frame.time_base), np.zeros((48, 64), np.uint8), [], [],
                                   lambda extra: output)

        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
        monkeypatch.setattr(cuda_frames, "CUDAFrames", DeviceFrames)
        monkeypatch.setattr(cuda_frames, "hwaccel", lambda device: None)
        config.update(detection_interval=3, tracking="flow")
    events = []
    before = set(threading.enumerate())
    with pytest.raises(RuntimeError, match="mux failed"):
        streams.process_stream("rtsp://camera/input", "rtsp://output/test", object(), config, stop, events.append)
    assert time.monotonic() - failed_at[0] < 2
    assert woken == [True]  # the input was still waiting when the failure was reported
    assert written == [0, 3600]
    assert events[-1]["stream_end"]["phase"] == "publish_write"
    assert events[-1]["stream_end"]["error_type"] == "RuntimeError"
    assert events[-1]["stats"]["stream"]["failed_frames"] == 1
    assert events[-1]["stats"]["stream"]["encoded_frames"] == 2
    assert stop.is_set() and closed.is_set()
    assert not [thread for thread in threading.enumerate() if thread not in before]
