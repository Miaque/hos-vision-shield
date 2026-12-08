"""GPU output thread wiring: off by default, CUDA device made current on the output thread, safe event lines."""

import io
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from vision_shield.config import Settings
from vision_shield.media.streams import stream_output_worker
from vision_shield.media.video import OutputWorker


def test_defaults_keep_the_serial_loop_on_both_paths():
    config = Settings(_env_file=None).model_dump()
    assert config["gpu_output_thread"] is False
    assert stream_output_worker(dict(config, inference_device="cpu")) is None
    assert stream_output_worker(dict(config, inference_device="cuda"), 0) is None


def test_flags_only_apply_to_their_own_path():
    cpu_flag = stream_output_worker(dict(inference_device="cuda", cpu_output_thread=True), 0)
    assert cpu_flag is None
    gpu_flag = stream_output_worker(dict(inference_device="cpu", gpu_output_thread=True))
    assert gpu_flag is None
    cpu = stream_output_worker(dict(inference_device="cpu", cpu_output_thread=True))
    try:
        assert cpu.thread.name == "stream-output" and cpu.queue.maxsize == 1
    finally:
        cpu.close()


def test_gpu_worker_sets_the_device_on_its_own_thread(monkeypatch):
    calls = []
    fake = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda d: calls.append((d, threading.current_thread().name))))
    monkeypatch.setitem(sys.modules, "torch", fake)
    worker = stream_output_worker(dict(inference_device="cuda", gpu_output_thread=True), 3)
    seen = []
    for value in range(5):
        worker.submit(seen.append, value)
    worker.close()
    worker.raise_error()
    assert calls == [(3, "stream-output-gpu")]
    assert worker.queue.maxsize == 2
    assert seen == list(range(5))


def test_init_failure_surfaces_and_skips_all_work():
    def init():
        raise RuntimeError("no CUDA context")

    seen = []
    worker = OutputWorker("test", init=init)
    with pytest.raises(RuntimeError, match="no CUDA context"):
        for value in range(10):
            worker.submit(seen.append, value)
        worker.close()
        worker.raise_error()
    worker.close(abort=True)
    assert seen == []


def test_concurrent_emits_never_interleave(monkeypatch):
    from vision_shield.media import child

    sink = io.StringIO()
    monkeypatch.setattr(child.sys, "stdout", sink)

    def spam(tag):
        for index in range(300):
            child.emit({"tag": tag, "index": index, "pad": "x" * 200})

    threads = [threading.Thread(target=spam, args=(tag,)) for tag in "abcd"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = sink.getvalue().splitlines()
    assert len(lines) == 1200
    assert all(json.loads(line)["pad"] == "x" * 200 for line in lines)
