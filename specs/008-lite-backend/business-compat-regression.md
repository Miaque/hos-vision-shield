# main 与 DETECTION_BACKEND=lite 业务兼容回归手册

对应 PR #2 第二条评审意见：基线是 main 在现有生产配置下的部署，候选是本分支在 `DETECTION_BACKEND=lite` 下的部署。两轮使用相同的业务请求、相同的输入素材和相同的外部依赖。遮挡框可以不同，业务行为和外部接口必须一致。验收证据是两轮的实测结果和对照报告，不接受“业务模块没改代码”或“单元测试通过”作为证据。

## 1. 工具组成

工具代码在 `tests/compat/`，运行时只通过 HTTP、RTSP、AMQP 和 Docker Engine 观察服务，不导入 `vision_shield`。

| 文件 | 作用 |
|---|---|
| `catalogue.py` | 用例目录（38 个用例和 12 个未覆盖项），由四份业务面清单的 140 个候选用例去重合并，每项都写明来源候选编号 |
| `runner.py` | 按目录顺序执行用例，保存原始证据（请求、状态码、响应体、带相对时刻的状态轨迹、通知、输出文件属性）和可比较的观测 |
| `support.py` | 素材 HTTP 服务、可控 RTSP TCP 代理、AMQP 通知消费、Docker Engine 套接字控制、PyAV/Pillow 探测、素材生成 |
| `compare.py` | 两份结果的逐字段比较，输出中文 Markdown 报告 |
| `normalize.py` | 证据脱敏（URL 凭据、IPv4、命令行给出的地址）和动态值归一 |

命令：

```bash
python -m tests.compat materials --samples samples --out <素材目录>
python -m tests.compat run --base-url <API> --label main|lite --out <结果.json> --materials <素材目录> [--case ID ...] ...
python -m tests.compat compare main.json lite.json --out report.md
python -m tests.compat list
```

服务本身没有 HTTP webhook，通知只走 RabbitMQ（`NOTIFICATION_TARGETS` 是 AMQP 队列目标）。所以工具的“通知接收端”是 AMQP 消费者：它消费 `hos.vision-shield.task-events.v1.<目标>` 队列，记录每条消息的到达时刻、属性和正文。

## 2. 比较规则

- 严格比较的字段：状态码、错误码与错误消息、响应字段集合、参数回显、状态是否只前进、终态 sequence、结果文件名与 Content-Type、输出容器、编码、profile、分辨率、像素格式、帧数、逐帧 PTS、音轨、通知条数、属性和正文（文件任务）、通知序号是否递增、event_id 是否重复、末条是否等于终态（流任务）、Redis 记录字段与释放标志（可选）、MEDIA_DIR 下的相对路径（可选）。
- 动态值按含义比较：任务 id 按出现顺序编号为 `<idN>`；时间戳只校验 `YYYY-MM-DD HH:MM:SS` 格式，另外检查 created_at ≤ updated_at；幂等键的本轮前缀统一为 `compat-<run>`。
- `time.*` 是业务时序（派发、取消/停止生效、失联判定、通知到达、重试间隔），两边相差不超过 max(5 秒, 50%) 算一致。
- `info.*` 是性能和分布（处理耗时、实时流帧计数、状态轨迹、就绪耗时、显存、竞态结果分布），报告里列出两边实测值，不参与判定。
- `mask.*` 是遮挡相关字段（结果字节数、文件 sha256、解码像素摘要、无目标图输出是否等于输入）。这些字段明确排除，报告第 4 节逐项列出两边取值，不会被静默丢弃。

## 3. 前提（两轮必须相同）

1. 只用测试环境：`bash scripts/deploy-server.sh --env test <分支>`，不要用 `--env prod`。
2. GPU 由服务器 `.env.compose.test` 里的 `GPU_DEVICE_ID` 选择，本轮用 3 号卡。两轮之间不改这个值，手册和工具里都不写死 UUID。
3. `.env.compose.test` 两轮保持逐字节相同。可以一直保留 `DETECTION_BACKEND=lite`：main 的 `compose.gpu.yaml` 给 worker 写死了 `quality_yolo`，这个变量在 main 上不生效。实际生效值由 DEP-01 从容器环境和容器内预检取证，不靠推断。
4. `SOURCE_ALLOWLIST` 必须包含运行工具的主机地址（即 `--advertise-host`，素材 HTTP 服务和 RTSP 代理都在这个地址上），也要包含回放源地址。
5. 通知类观测需要 `NOTIFICATION_TARGETS` 中有一个只给本工具用的目标（例如 `test.compat`），同时配置好 `VISION_SHIELD_NOTIFICATION_AMQP_URL`。工具会确认并消费该队列里的全部消息。缺这一项时，通知字段在报告中标为未覆盖。
6. 回放源：`docker-compose -f compose.replay.yaml ...` 启动的 `video-replay` 容器提供 `replay/rfm-01..03`，端口 8555。
7. 运行期间不要有其他任务。演示流会占用 stream-worker 槽位（STR-02 依赖 3 个空闲槽位），停演示流之前先征得负责人同意。每个用例开始前，工具都会检查活跃任务；有外来任务时，该用例记为“前提不满足”。
8. 两轮使用同一个素材目录、同一个工具镜像、同一个工具提交。

## 4. 每个用例需要什么

| 条件 | 用例 | 说明 |
|---|---|---|
| 仅 HTTP 加素材 | API-01、API-02、IMG-01～09、FILE-10～13、VID-01～09（VID-07 的杀子进程部分需要 Docker）、RES-01 | 素材由 `materials` 从 `samples/` 的 `official-demo.jpg`、`opencv-licenseplate.jpg`、`real-stream-20s.mp4` 生成。URL 类用例使用工具自带的素材 HTTP 服务（`--media-port`，默认 18080） |
| 回放 RTSP 源 | STR-01～09 | `--rtsp-source` 可以给多次（rfm-01..03）。STR-03/04/05 经工具自带的 TCP 代理（`--proxy-port`，默认 18554）制造断源、卡住和推流不可达 |
| AMQP | 所有带通知观测的用例 | `VS_COMPAT_AMQP_URL` 加 `--amqp-target`，只给本工具用 |
| Docker Engine 套接字 | DEP-01、FILE-14、FILE-15、VID-07（部分）、STR-07、STR-08、CTL-01、RES-01（部分） | 按 compose 标签停启或强杀 file-worker、stream-worker、api、reconciler、notifier、mediamtx，并在 worker 容器内执行预检。`--compose-project vision-shield-test` |
| Redis 只读（可选） | 文件和流用例的 `record` 字段、RES-01 | `VS_COMPAT_REDIS_URL`，只读取 `vs:task:*`、活跃集合和通知集合 |
| MEDIA_DIR 只读（可选） | 文件用例的 `storage` 字段、API-02 | `--media-dir`，记录 `<id>/source.bin`、`attempt-N/result.*` 等相对路径 |
| `--long-seconds` | STR-09 | 默认不跑 |

单轮预计 35～50 分钟（不含 STR-09）。最耗时的是故障后冷加载，以及 worker 重启后等待就绪。

## 5. 执行步骤（测试服务器）

以下命令在部署目录外操作，所有地址都从 `.env.compose.test` 读入环境变量，不写进文件，也不回显。

```bash
DEPLOY_DIR=<测试部署目录>            # 已有的 vision-shield-test 部署 checkout
HARNESS_DIR=<部署目录之外的新目录>     # 只放本工具代码，避免部署切分支时被改动
WORK=<结果目录>; mkdir -p "$WORK"
HARNESS_BRANCH=<包含 tests/compat 的分支>   # 本 PR 分支
LITE_BRANCH=<待验收的 lite 分支>

# 0. 准备（一次）：检出工具代码；读入地址和凭据（不 echo）
git -C "$DEPLOY_DIR" fetch origin "$HARNESS_BRANCH"
git -C "$DEPLOY_DIR" worktree add --detach "$HARNESS_DIR" FETCH_HEAD
HARNESS_COMMIT=$(git -C "$HARNESS_DIR" rev-parse HEAD)
set -a; . <(grep -E '^(BIND_ADDRESS|API_PORT|MEDIA_DIR)=' "$DEPLOY_DIR/.env.compose.test"); set +a
export VS_COMPAT_REDIS_URL="$(sed -n "s/^REDIS_URL=//p" "$DEPLOY_DIR/.env.compose.test" | tr -d "'\"")"
export VS_COMPAT_AMQP_URL="$(sed -n "s/^VISION_SHIELD_NOTIFICATION_AMQP_URL=//p" "$DEPLOY_DIR/.env.compose.test" | tr -d "'\"")"
export VS_COMPAT_BASE_URL="http://$BIND_ADDRESS:$API_PORT" VS_COMPAT_ADVERTISE_HOST="$BIND_ADDRESS"
export VS_COMPAT_RTSP_SOURCES="rtsp://$BIND_ADDRESS:8555/replay/rfm-01,rtsp://$BIND_ADDRESS:8555/replay/rfm-02,rtsp://$BIND_ADDRESS:8555/replay/rfm-03"
export VS_COMPAT_AMQP_TARGET=test.compat     # 须在 NOTIFICATION_TARGETS 中且只给本工具用

# 工具镜像：用 main 轮构建出的测试 CPU 镜像固定一个标签，两轮都用它（镜像内已有 httpx/aio-pika/av/Pillow/redis）
harness() {
  docker run --rm --network host --user "$(id -u):$(id -g)" \
    --group-add "$(stat -c %g /var/run/docker.sock)" \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$HARNESS_DIR":/harness:ro -v "$DEPLOY_DIR/samples":/samples:ro -v "$WORK":/work \
    -v "$MEDIA_DIR":/media-ro:ro -w /harness -e PYTHONPATH=/harness -e PYTHONDONTWRITEBYTECODE=1 \
    -e VS_COMPAT_BASE_URL -e VS_COMPAT_ADVERTISE_HOST -e VS_COMPAT_RTSP_SOURCES -e VS_COMPAT_AMQP_URL \
    -e VS_COMPAT_AMQP_TARGET -e VS_COMPAT_REDIS_URL -e VS_COMPAT_MEDIA_DIR=/media-ro \
    --entrypoint python vs-compat-harness:pinned -m tests.compat "$@"
}
run_round() {   # $1=标签 $2=部署分支
  harness run --label "$1" --out "/work/$1.json" --materials /work/materials \
    --docker-socket /var/run/docker.sock --compose-project vision-shield-test \
    --deployed-commit "$(git -C "$DEPLOY_DIR" rev-parse HEAD)" --deployed-ref "$2" \
    --harness-commit "$HARNESS_COMMIT" 2>&1 | tee "$WORK/$1.log"
}

# 1. 基线：部署 main
cd "$DEPLOY_DIR" && bash scripts/deploy-server.sh --env test main
docker tag vision-shield-test:cpu vs-compat-harness:pinned
harness materials --samples /samples --out /work/materials   # 只生成一次；manifest.json 记录每个素材的 sha256
run_round main main

# 2. 候选：部署 lite 分支，DETECTION_BACKEND=lite 已在 .env.compose.test 中
cd "$DEPLOY_DIR" && bash scripts/deploy-server.sh --env test "$LITE_BRANCH"
run_round lite "$LITE_BRANCH"

# 3. 对照
harness compare /work/main.json /work/lite.json --control /work/main2.json --out /work/report.md   # --control 可省略，见 5.1
```

说明：

- `materials` 的输出列出缺失项。`res640.mp4`、`res1280.mp4`、`yuv444.mp4`、`wide.mp4`、`long-duration.mp4` 需要 PyAV 自带 libx264；如果测试镜像里的 PyAV 没有 libx264，可以在开发机上用同一命令生成后把整个目录拷到 `$WORK/materials`。两轮只要用同一个目录即可，报告会比对清单的 sha256。
- 单独重跑某个用例：`run_round` 末尾追加 `--case STR-04`，或者直接调用 `harness run ... --case STR-04`。比较时没跑的用例记为“未执行”。
- 容器内预检（DEP-01）会在 file-worker 和 stream-worker 各额外加载一次模型，运行前确认 3 号卡有余量。如需跳过，加 `--no-preflight-exec`，但此时运行时证明只剩容器环境变量这一项。
- 故障类用例会停启或强杀本项目的容器。每个用例结束后，工具会把所有服务拉起并等待 `/health/ready`。如果中途中断，执行 `docker-compose --env-file .env.compose.test -p vision-shield-test -f compose.yaml -f compose.gpu.yaml -f compose.test.yaml up -d --no-build` 恢复。
- 结果 JSON 已脱敏：URL 凭据、IPv4、API 地址、本机地址、回放源地址、AMQP 和 Redis 地址都替换成占位符，环境变量里的口令类只保留短摘要。

### 5.1 2026-12-14 实跑时补充的注意事项

- **main 对照轮**：同一 main 部署再跑一轮（例如 `run_round main2 main`），比较时加 `--control /work/main2.json`。以下字段 main 自己两次运行就会不同，不加对照轮会被误报为不一致：并发派发先后（`dispatch_s`）、排队任务被取消前是否已派发（`dispatch_pending`，reconciler 每 5 秒扫描一次）、流统计里值为 0 时不输出的音频计数、源不可达的重试间隔观测值、慢请求 408 的 `error` 字段。两轮还没覆盖到的波动，按 `compat-results/README.md` 的方法对照代码复核。
- **测试环境 file-worker 硬解**：`compose.test.yaml`（main 和本分支相同）只给 file-worker 映射一张卡，580 驱动下容器内 NVDEC 失败，所有视频任务都 `processing_failed`。两轮比较之前，都先给 file-worker 叠一份和 stream-worker 相同的整卡映射覆盖文件（`devices: !override` 加 `count: all`，再加 `CUDA_VISIBLE_DEVICES: ${GPU_DEVICE_ID}`），用 `up -d --no-deps file-worker` 重建；两个版本都叠同一份。部署脚本每次部署都会重建 file-worker，部署后要再叠一次。
- **端口**：共享服务器上默认的 18080 / 18554 可能已被占用，先用 `ss -ltn` 查，再用 `--media-port` / `--proxy-port` 换成空闲端口（这次用 38080 / 38554）。
- `--label` 只能含字母、数字、下划线（例如 `branch_qy`，不能写 `branch-qy`）。
- 部署脚本会重建 worker。要在同一分支上先测默认后端、再测 lite：部署时在命令前加 `DETECTION_BACKEND=quality_yolo`，shell 变量优先于 env 文件；测完再不带这个变量执行一次 `up -d --no-deps file-worker stream-worker`，切回 env 文件里的 lite。`restart` 不会重读配置，必须用 `up -d` 重建容器。

## 6. 报告结构

`report.md` 依次包含：

1. 部署事实：两轮的部署提交 SHA、引用、工具提交、素材清单摘要、健康接口。
2. 运行时后端证明：worker 容器的 `DETECTION_BACKEND`、`INFERENCE_DEVICE`、`DEBUG`，以及容器内预检的 `backend`、`lite_providers`、`lite_precision`（main 为 `primary_face_providers`）。
3. 两轮各服务容器生效环境变量的差异。
4. 对照表：用例｜main 实际结果｜启用 lite 后实际结果｜是否一致｜证据。
5. 差异明细，以及排除的遮挡相关字段、信息字段的两边取值。
6. 评审要求逐条追溯到用例和结论。
7. 未覆盖项及原因，分为设计上不覆盖的项、本轮运行时未执行的项。

## 7. 设计上不覆盖的项

见 `tests/compat/catalogue.py` 的 `NOT_COVERED`，报告第 6 节会原样列出。包括：容量上限 429、磁盘满或 Redis 中断（会影响共享依赖）、运行期 GPU/模型故障注入、外部推流成功路径、RTMP 输入、HEVC/非 AAC 音频源、断源后换分辨率、旋转元数据视频、DEBUG=true 差异、lite 错误配置启动失败、缺 YuNet 的行为证明、运行中重新部署。
