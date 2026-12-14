"""GPU 部署锁应沿用共同版本，不改变本机依赖来源。"""

from pathlib import Path
import re
import tomllib

import pytest
import yaml

from packaging.markers import default_environment
from packaging.requirements import Requirement


@pytest.mark.parametrize("backend", ["cu126", "cu130"])
def test_gpu_lock_keeps_common_versions_and_root_requirements(backend):
    root = Path(__file__).resolve().parents[2]
    lock = tomllib.loads((root / "uv.lock").read_text("utf-8"))
    versions = {}
    for package in lock["package"]:
        versions.setdefault(package["name"], set()).add(package["version"])
    text = (root / f"deploy/requirements-{backend}.txt").read_text("utf-8")
    gpu = dict(re.findall(r"(?m)^([a-z0-9-]+)==([^\s\\]+)", text))
    assert gpu["torch"] == f"2.14.1+{backend}" and gpu["torchvision"] == f"0.29.1+{backend}"
    changed = {"torch", "torchvision"}
    if backend == "cu130":
        assert gpu["onnxruntime-gpu"] == "1.31.1"
        assert gpu["cuda-bindings"].startswith("13.0.")
        assert gpu["nvidia-nvjitlink"].startswith("13.0.")
        changed.update({"onnxruntime-gpu", "cuda-bindings", "cuda-toolkit"})
    for name in gpu.keys() & versions.keys() - changed:
        assert gpu[name] in versions[name], name
    environment = {**default_environment(), "sys_platform": "linux", "platform_machine": "x86_64",
                   "python_version": "3.12", "python_full_version": "3.12.14"}
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    for raw in project["project"]["dependencies"] + project["project"]["optional-dependencies"]["cuda"]:
        requirement = Requirement(raw)
        if backend == "cu130" and requirement.name == "onnxruntime-gpu":
            requirement = Requirement("onnxruntime-gpu==1.31.1")
        if requirement.marker is None or requirement.marker.evaluate(environment):
            assert gpu[requirement.name] in requirement.specifier, raw
    # 每项 pin 必须保留至少一个哈希，禁止用未锁定的索引结果补齐。
    for block in re.split(r"\n(?=[a-z0-9-]+==)", text):
        if re.search(r"(?m)^[a-z0-9-]+==", block):
            assert "--hash=sha256:" in block


def test_image_dependency_layers_do_not_depend_on_source_or_readme():
    root = Path(__file__).resolve().parents[2]
    text = (root / "deploy/Dockerfile").read_text("utf-8")
    application_copy = min(match.start() for match in re.finditer(r"(?m)^COPY .*", text)
                           if "src/" in match[0] or "README.md" in match[0])
    dependencies = text[:application_copy]
    application = text[application_copy:]
    assert "--no-install-project" in dependencies, "CPU 依赖须在复制源码前独立安装"
    assert "uv pip sync" in dependencies and "--require-hashes" in dependencies
    assert "FROM dependencies AS builder" in dependencies
    assert "uv build --wheel" in application
    assert "COPY --from=dependencies /opt/venv /opt/venv" in application
    assert "COPY --from=builder /opt/venv" not in application
    assert "uv pip install" in application and "--no-deps /dist/*.whl" in application


def test_rtsp_test_locks_pyav_source_version_hash_and_offline_install():
    root = Path(__file__).resolve().parents[2]
    lock = (root / "deploy/requirements-rtsp-test.txt").read_text("utf-8")
    source = re.search(r"(?m)^# Source: (ghcr\.io/miaque/pyav-runtime:[^\s]+@sha256:[0-9a-f]{64})$", lock)[1]
    entry = " ".join(line.rstrip("\\").strip() for line in lock.splitlines()
                     if line.strip() and not line.startswith("#"))
    pin = re.fullmatch(r"(av==[^\s]+)\s+--hash=sha256:([0-9a-f]{64})", entry)
    assert pin, "测试 PyAV 必须精确锁定版本和 wheel SHA-256"
    requirement = Requirement(pin[1])
    version = next(iter(requirement.specifier)).version
    assert f":{version.replace('+', '-')}@sha256:" in source
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    declared = next(Requirement(raw) for raw in project["project"]["dependencies"]
                    if Requirement(raw).name == "av")
    assert version in declared.specifier
    dockerfile = (root / "deploy/Dockerfile").read_text("utf-8")
    assert f"FROM {source} AS pyav-artifact" in dockerfile
    stage = dockerfile.split("FROM app-runtime AS rtsp-test\n", 1)[1].split("\nFROM ", 1)[0]
    assert "COPY deploy/requirements-rtsp-test.txt ./deploy/" in stage
    assert "--require-hashes" in stage and "--no-index" in stage and "--no-deps" in stage
    assert "--find-links /wheels" in stage and "-r deploy/requirements-rtsp-test.txt" in stage
    assert "/wheels/*.whl" not in stage


def test_production_image_inherits_verified_pyav_runtime():
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "deploy/Dockerfile").read_text("utf-8")
    stages = re.findall(r"(?m)^FROM (\S+) AS (\S+)$", dockerfile)
    assert stages[-1] == ("rtsp-test", "runtime")


def test_production_mediamtx_uses_verified_artifact_and_absolute_timestamps():
    root = Path(__file__).resolve().parents[2]
    artifact = (root / "deploy/Dockerfile.mediamtx-test").read_text("utf-8").strip().removeprefix("FROM ")
    services = yaml.safe_load((root / "compose.yaml").read_text("utf-8"))["services"]
    mediamtx = services["mediamtx"]
    assert mediamtx["image"] == artifact
    assert mediamtx["environment"]["MTX_PATHDEFAULTS_USEABSOLUTETIMESTAMP"] == "true"


def test_cpu_image_installs_onnxruntime_for_fast_backend():
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    fast = [Requirement(raw) for raw in project["project"]["optional-dependencies"]["fast"]]
    runtime = next(requirement for requirement in fast if requirement.name == "onnxruntime")
    lock = tomllib.loads((root / "uv.lock").read_text("utf-8"))
    locked = next(package for package in lock["package"] if package["name"] == "onnxruntime")
    assert locked["version"] in runtime.specifier
    assert any("cp312" in wheel["url"] and "manylinux" in wheel["url"] and "x86_64" in wheel["url"]
               for wheel in locked["wheels"])
    # Only the CPU branch lacks onnxruntime-gpu; the fast backend imports onnxruntime when it loads.
    cpu = re.search(r"(?m)^\s*cpu\) (uv sync [^;]*);;", (root / "deploy/Dockerfile").read_text("utf-8"))[1]
    assert "--locked" in cpu and "--extra fast" in cpu and "--extra cuda" not in cpu
    for backend in ("cu126", "cu130"):
        assert re.search(r"(?m)^onnxruntime-gpu==", (root / f"deploy/requirements-{backend}.txt").read_text("utf-8"))


def test_cpu_compose_passes_worker_detection_settings_with_code_defaults():
    from vision_shield.config import Settings

    root = Path(__file__).resolve().parents[2]
    services = yaml.safe_load((root / "compose.yaml").read_text("utf-8"))["services"]
    example = (root / "deploy/compose.env.example").read_text("utf-8")
    names = ("DETECTION_BACKEND", "INFERENCE_THREADS", "OPENCV_THREADS", "FAST_FACE_SIDE", "CPU_OUTPUT_THREAD")
    shared = services["api"]["environment"]
    for worker in ("file-worker", "stream-worker"):
        environment = services[worker]["environment"]
        for name in names:
            default = Settings.model_fields[name.lower()].default
            default = str(default).lower() if isinstance(default, bool) else str(default)
            assert environment[name] == f"${{{name}:-{default}}}", (worker, name)
            assert re.search(rf"(?m)^(?:# )?{name}=", example), name
        assert {key: value for key, value in environment.items() if key not in names} \
            == {key: value for key, value in shared.items() if key != "DETECTION_BACKEND"}
    # compose.gpu.yaml shares the env file: services without a GPU must not receive quality_yolo/lite.
    for name in ("api", "reconciler", "notifier"):
        assert services[name]["environment"]["DETECTION_BACKEND"] == "quality"
        assert services[name]["environment"]["INFERENCE_DEVICE"] == "cpu"
