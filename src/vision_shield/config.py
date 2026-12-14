"""Validated deployment settings; no network or model loading at import time."""

import ipaddress
import re
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveCount = Annotated[int, Field(gt=0)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    debug: bool = False
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:16379/0")
    media_root: Path = Path("data")
    detection_backend: Literal["quality", "quality_yolo", "fast", "cpu", "egoblur", "lite"] = "quality"
    inference_device: Literal["cpu", "cuda"] = "cpu"
    face_model_path: Path = Path("models/yunet_face.onnx")
    plate_model_path: Path = Path("models/hyperlpr_plate.onnx")
    egoblur_face_model_path: Path = Path("models/face.jit")
    egoblur_plate_model_path: Path = Path("models/license_plate.jit")
    detection_max_side: Annotated[int, Field(ge=320, le=1920)] = 1280
    detection_box_padding: Annotated[float, Field(ge=0, le=0.5, allow_inf_nan=False)] = 0.15
    # 每个媒体子进程的计算线程。多 worker 并发时按「worker 数 × 线程数 ≈ 物理核数」下调，避免互相抢核。
    inference_threads: Annotated[int, Field(ge=1, le=64)] = 4
    opencv_threads: Annotated[int, Field(ge=1, le=64)] = 2
    # fast 后端 YOLO 人脸全图输入的最长边；越小越快，远处小脸越容易漏。
    fast_face_side: Annotated[int, Field(ge=320, le=1920)] = 960
    # lite 后端：YOLO 人脸全图边长（不超过画面长边；960 让 960 宽画面里的小脸按原尺寸看）；
    # HyperLPR 分块边长（0 = 只看整帧一张 320 图，4K 车牌会全漏）；FP16 权重。
    lite_face_side: Annotated[int, Field(ge=160, le=1920)] = 960
    lite_plate_tile: Annotated[int, Field(ge=0, le=3840)] = 960
    lite_fp16: bool = True
    # lite 车牌接受阈值（HyperLPR 解码只保留 > 0.25）。
    lite_plate_accept: Annotated[float, Field(ge=0.25, le=1, allow_inf_nan=False)] = 0.25
    # 整帧检测时，画面长边 ≥ 该值就加跑 EgoBlur 车牌（局部复查不跑）。默认 1：任何尺寸的画面都跑，不是只在大画面兜底
    # （均衡版）；调大才变成只在大画面跑；0 = 不加载 EgoBlur（极速版，只用 YOLO + HyperLPR）。
    lite_gen1_min_side: Annotated[int, Field(ge=0, le=7680)] = 1
    # EgoBlur 车牌输入最长边（lite 专用）；1920 让 4K 远处小车牌仍可见。
    lite_gen1_side: Annotated[int, Field(ge=320, le=1920)] = 1920
    # lite 人脸接受阈值（YOLO 候选同时放宽到不高于此值）。
    lite_face_accept: Annotated[float, Field(ge=0.1, le=1, allow_inf_nan=False)] = 0.2
    # lite：长边 ≤ 该值的画面，HyperLPR 按 320 原分辨率分块看（整帧缩到 320 时 640x480 车牌只剩约 10x5 像素；1280x720 = 16 块）；0 = 关闭。
    lite_plate_native_side: Annotated[int, Field(ge=0, le=1280)] = 1280
    # lite 遮挡框外扩（每边）：车牌上下 = max(框高 × 比例, 像素下限)，人脸四周 = 框宽/框高 × 比例。
    # 车牌只有约 10 像素高，跟踪差 1～2 像素就会露边，所以给像素下限；大框不跟着多扩。
    lite_plate_pad_y: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.15
    lite_plate_pad_min_px: Annotated[float, Field(ge=0, le=20, allow_inf_nan=False)] = 3
    lite_face_pad: Annotated[float, Field(ge=0, le=0.5, allow_inf_nan=False)] = 0.25
    # lite：EgoBlur 车牌分数在该值到 0.3 之间时，要 HyperLPR 同框（或放大复查）确认才遮；0 = 不收弱框。
    lite_gen1_confirm: Annotated[float, Field(ge=0, le=0.3, allow_inf_nan=False)] = 0.1
    lite_gen1_zoom: bool = True
    # lite：整帧检测里 HyperLPR 的框要有第二意见才遮（同框有 EgoBlur 候选、最近 4 次整帧检测里已接受过、或放大约 3 倍复查确认）。
    lite_plate_confirm: bool = True
    # 文件任务 CPU 编码（libx264）预设：slow 体积最小最慢；检测提速后编码可能成为瓶颈。实时流固定 ultrafast。
    # CPU 路径把编码和写出放到单独线程，与下一帧的检测并行；遮挡结果和帧顺序不变。GPU 路径不受影响。
    cpu_output_thread: bool = False
    # GPU 实时流：NVENC 编码、输出节奏等待和封装写出放到单独线程，与下一帧的检测并行；遮挡像素和帧顺序不变。
    gpu_output_thread: bool = False
    file_encoder_preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"] = "slow"
    mediamtx_control_url: str = "http://127.0.0.1:9997"
    rtsp_public_base_url: str = "rtsp://127.0.0.1:8554"
    rtsp_publish_base_url: str | None = None
    source_allowlist: list[str] = Field(default_factory=list)

    file_task_limit: PositiveCount = 100
    stream_task_limit: PositiveCount = 100
    message_limit: PositiveCount = 100
    notification_limit: PositiveCount = 1000
    media_disk_high_watermark: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.95
    notification_targets: list[Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*(?:\.[a-z][a-z0-9-]*)*$",
                                                     max_length=64)]] = Field(default_factory=list)
    vision_shield_notification_amqp_url: SecretStr = SecretStr("")
    frame_buffer_size: PositiveCount = 2
    stream_output_pacing: bool = True
    stream_diagnostics: bool = True
    stream_e0_diagnostics: bool = True
    audio_buffer_seconds: PositiveSeconds = 16
    audio_buffer_bytes: PositiveCount = 4 * 1024 * 1024
    max_image_bytes: PositiveCount = 20 * 1024 * 1024
    max_image_pixels: PositiveCount = 40_000_000
    max_video_bytes: PositiveCount = 2 * 1024 * 1024 * 1024
    max_video_seconds: PositiveSeconds = 3600
    max_video_width: PositiveCount = 3840
    max_video_height: PositiveCount = 2160

    http_connect_timeout: PositiveSeconds = 5
    http_read_timeout: PositiveSeconds = 30
    download_timeout: PositiveSeconds = 1800
    upload_timeout: PositiveSeconds = 1800
    rtsp_connect_timeout: PositiveSeconds = 10
    rtsp_read_timeout: PositiveSeconds = 10
    heartbeat_seconds: PositiveSeconds = 5
    lease_seconds: PositiveSeconds = 20
    reconcile_seconds: PositiveSeconds = 5
    process_stop_timeout: PositiveSeconds = 10

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: SecretStr) -> SecretStr:
        url = urlsplit(value.get_secret_value())
        if url.scheme not in {"redis", "rediss"} or not url.hostname:
            raise ValueError("REDIS_URL must use redis:// or rediss://")
        return value

    @field_validator("vision_shield_notification_amqp_url")
    @classmethod
    def validate_amqp_url(cls, value: SecretStr) -> SecretStr:
        """独立通知连接只允许 AMQP，凭据不进入错误信息。"""
        raw = value.get_secret_value()
        if raw and (urlsplit(raw).scheme not in {"amqp", "amqps"} or not urlsplit(raw).hostname):
            raise ValueError("通知连接必须使用 amqp:// 或 amqps://")
        return value

    @field_validator("mediamtx_control_url", "rtsp_public_base_url", "rtsp_publish_base_url")
    @classmethod
    def validate_service_url(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        url = urlsplit(value)
        schemes = {"http", "https"} if info.field_name == "mediamtx_control_url" else {"rtsp"}
        if (
            url.scheme not in schemes
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid service URL (credentials and query are not allowed)")
        return value.rstrip("/")

    @field_validator("source_allowlist")
    @classmethod
    def validate_allowlist(cls, values: list[str]) -> list[str]:
        for value in values:
            try:
                network = ipaddress.ip_network(value)
            except ValueError:
                if not re.fullmatch(r"[a-zA-Z0-9]+(?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?", value):
                    raise ValueError("Allowlist requires exact hosts, IP addresses or CIDRs")
            else:
                if network.prefixlen == 0:
                    raise ValueError("An unrestricted network is not an allowlist")
        return values

    @model_validator(mode="after")
    def validate_lease(self) -> Self:
        if self.notification_targets and not self.vision_shield_notification_amqp_url.get_secret_value():
            raise ValueError("AMQP 通知必须配置 VISION_SHIELD_NOTIFICATION_AMQP_URL")
        if self.detection_backend == "quality_yolo" and self.inference_device != "cuda":
            raise ValueError("quality_yolo requires CUDA inference")
        if self.detection_backend == "fast" and self.inference_device == "cuda":
            raise ValueError("fast 检测策略仅用于 CPU；GPU 请选择 quality_yolo")
        if self.detection_backend == "lite" and self.inference_device != "cuda":
            raise ValueError("lite 检测策略需要 CUDA")
        if self.detection_backend == "cpu" and self.inference_device == "cuda":
            raise ValueError("轻量 cpu 检测策略不支持 CUDA，请选择 quality 或 egoblur")
        if self.heartbeat_seconds >= self.lease_seconds:
            raise ValueError("HEARTBEAT_SECONDS must be less than LEASE_SECONDS")
        return self
