# 默认后端回归方案（PR #2 评审意见 1）

对象：`feat/lite-backend`（`37f747f`）相对 `main`（`d023531`）。本文只回答一件事：不选 lite 时（GPU 默认 `quality_yolo`，CPU 默认 `quality`），这个 PR 改了什么、怎么在测试服务器上量出来。

本文是方案和待填的记录表。本机没有 GPU，第 4 节的命令都没有在服务器上跑过，第 6 节的数字全部待填；只有第 5 节的单元测试是本机实际执行的结果。

## 1. 先更正两处说法

1. lite 的 EgoBlur（Gen1）车牌不是“只在大画面兜底”。`LITE_GEN1_MIN_SIDE` 默认是 1（`src/vision_shield/config.py:46`、`compose.gpu.yaml:64/102`），判断条件是整帧检测且画面长边 ≥ 该值（`src/vision_shield/detection/lite.py:261`），所以默认配置下任何尺寸的整帧检测都会加跑一次 Gen1 车牌（输入最长边 `LITE_GEN1_SIDE=1920`）；只有局部复查不跑。调大该值才是“只在大画面跑”，设 0 才不加载 Gen1。
2. “不设 `DETECTION_BACKEND=lite` 时行为与 main 相同”不成立。下面第 2 节列出的改动对默认后端同样生效，其中 Gen1 预录 CUDA Graph 没有开关。

## 2. main..HEAD 中会影响默认后端的改动

行号为本分支的行号。“默认”指不带任何新环境变量、不带请求头的部署。

| # | 位置 | 改了什么 | 开关及默认值 | 对默认后端的预期影响 |
|---|---|---|---|---|
| 1 | `detection/egoblur.py:32-53`（`_HalfPlate`），调用点 `detection/yolo.py:22` | 加载时用全零输入把 19 种局部复核尺寸逐个跑一遍，预先录好 CUDA Graph | 无环境开关；`precapture_local=True` 是参数默认值，只有 lite 传 False。只在 `quality_yolo` 且显卡计算能力主版本 ≥ 8 时走到；CPU 的 `quality`、GTX 1080 不受影响 | 启动：模型加载变慢（19 次“3 次预热 + 录制 + 回放”）。显存：每个进程多 19 张图的静态输入和共享显存池（提交 `d993668` 说 lite 不预录“每路约省 200 MB”，其中含归还 FP32 权重块，默认后端的实际增量待测）。吞吐：局部确认不再走 eager 主干（提交 `007b34f` 称每次约 11 ms 主机时间），应变快。遮挡框：预期一致，回放与 eager 是同一批 kernel，但没有保证，须逐框对比 |
| 2 | `detection/plate_graph.py:16-22, 66` | 缓存准入从“最先出现的 2 种尺寸”改为“19 种局部尺寸全收 + 其他尺寸最多 2 种” | 无开关 | main 上启动预检的 320×320 占掉一个名额，只剩 1 个给整帧；常驻进程换到第二种分辨率后整帧一直走 eager。本分支整帧有 2 个名额。吞吐：同一进程处理第二种分辨率时变快。显存：多一张整帧图。预录形状与假设不符时会清空缓存退回懒加载，但准入规则仍是新的 |
| 3 | `detection/plate_graph.py:52, 79-83` | 所有图共用一个显存池（`graph_pool_handle`） | 无开关 | 显存增量比每张图独立分配小；正确性依赖“回放后立即 clone、Gen1 只在检测线程上跑”。新增 `stats` 计数（回放/录制/eager），不影响结果 |
| 4 | `redaction.py:104` | 场景重置帧在模板跟踪下立即整帧检测 | 无开关；只在 `detection_interval=3` 且 `tracking=template` 时有差别 | 默认组合不受影响：文件任务是间隔 1 + template（本来每帧检测），实时流是间隔 3 + flow（条件被 `tracking != "flow"` 排除）。显式 `X-Detection-Interval: 3` 且不带 flow 的任务：切场景后最多两帧漏遮被修掉，遮挡框会变多，每次切场景多一次整帧检测 |
| 5 | `redaction.py:96-98, 169, 195` | 重置时调用检测器的 `forget_scene`；人脸保留时长读 `face_hold_seconds` | 只有 lite 定义这两个属性 | 默认后端无影响（取不到属性时走原来的 0.2 秒） |
| 6 | `detection/__init__.py:20-36` | `load_detector` 之后统一再设一次 OpenCV / Torch 线程数 | `OPENCV_THREADS` 默认 2、`INFERENCE_THREADS` 默认 4（`config.py:33-34`）；CPU `compose.yaml` 的 worker 现在透传这两个变量，默认值与代码相同；未设置时容器内就是默认值 | `quality_yolo` / `quality`：main 在构造函数里已经设成 2 / 4，数值不变。非默认后端有变化：`cpu` 后端若进程里已导入 torch，线程数从“全部核”变成 4；`egoblur` 后端的 OpenCV 从默认变成 2。ONNX Runtime 的 `intra_op_num_threads=1` 没动 |
| 7 | `compose.gpu.yaml:58, 96` | `DETECTION_BACKEND` 从写死 `quality_yolo` 改成 `${DETECTION_BACKEND:-quality_yolo}` | 默认仍是 `quality_yolo` | 部署用的 env 文件或 shell 里只要有 `DETECTION_BACKEND`（例如测 lite 时留下的），GPU worker 就不再是默认后端。根目录 `.env.example` 写的是 `DETECTION_BACKEND=quality`，照抄进 env 文件会把 GPU worker 换成 `quality`。回归前必须核对实际生效值（4.0 节） |
| 8 | `media/streams.py:32-45, 390, 506, 560, 598`；`compose.yaml:18` | GPU / CPU 实时流可选输出线程 | `GPU_OUTPUT_THREAD` 默认 false、`CPU_OUTPUT_THREAD` 默认 false | 默认不建线程，串行路径的 `processing` / `phase` 记账与 main 相同；`mux_video` 的异常分支多一次线程判断。打开后才改变编码与检测的并行关系 |
| 9 | `media/video.py:128, 156, 200-225` | 文件任务可选输出线程；libx264 预设可配 | `CPU_OUTPUT_THREAD` 默认 false；`FILE_ENCODER_PRESET` 默认 slow | 默认无变化。预设只作用于 CPU 的 libx264，NVENC 参数没动；音频写出改成闭包，逻辑相同 |
| 10 | `media/child.py:20-28` | 子进程事件改为加锁后一次写出整行 | 无开关 | 输出内容相同，只是不会被别的线程插进半行 |
| 11 | `media/live_diagnostics.py:23, 56, 82, 110` | 只有检测线程归因阶段耗时；操作记录加锁；`effective_config` 多了 `gpu_output_thread` | 仅 `DEBUG=true` 时存在 | 业务无影响。`runtime_fingerprint` 把 `effective_config` 算进哈希，所以同一配置下 main 与本分支的 E0 指纹必然不同，不能拿指纹相等当“环境一致”的判据 |
| 12 | `media/runner.py:118-122` | 常驻子进程的配置指纹多了线程数和 lite 参数 | 无开关 | 这些值不变时不会多重启子进程 |
| 13 | `config.py:24-68`、`detection/preflight.py:22, 96` | 新后端枚举、新配置项、lite / fast 的预检分支 | — | `quality_yolo` / `quality` 的权重清单和预检判断不变 |
| 14 | `pyproject.toml`、`uv.lock` | 新增互斥的 `fast` 可选依赖，锁文件格式 revision 3 → 5 | — | GPU 镜像按 `deploy/requirements-cu1xx.txt` 安装，文件未改。CPU 镜像走 `uv sync --locked`，不装 extras，依赖版本不变；锁文件格式变化能否被镜像里固定的 uv 0.13.0 接受，只能靠实际构建确认（PR 描述称多次 `--env test` 部署成功，本文未复核） |

结论：默认后端下，真正需要用数据回答的是第 1～3 行（启动、显存、吞吐、遮挡框）和第 4 行（间隔 3 + template 的遮挡框）。第 7 行是测量前必须排除的操作风险。其余几行在默认值下是等价改写，由第 5 节的单元测试覆盖。

## 3. 仓库里已有和缺的工具

| 需要 | 已有 | 结论 |
|---|---|---|
| 逐帧遮挡框、main 对分支逐框对比 | `specs/008-my-server-live-stall/compare-quality.py` 只在同一份代码里比“有图 / 无图”两个检测器的输出哈希；`host_profile` 的 `record_masks` 只在 `DEBUG=true` + profiling 下记录，且 64 KiB 截断；`scripts/evaluate-robot-media.py` 只看前 3 帧 | 缺。新增 `scripts/default-backend-regression.py`（`dump` / `diff`） |
| 启动 / 预检耗时 | `DEBUG=true` 时 worker 日志的“模型预检通过：{…}”带 `model_load_seconds`、`warmup_seconds`（`media/child.py`、`jobs/worker.py:56`）；`python -m vision_shield.detection.preflight` 只给通过与否 | 服务级用日志；冷进程用新脚本的 `startup` |
| 显存 | `specs/008-my-server-live-stall/capture-resources.py`（卡号写死，每 5 秒采 `nvidia-smi`）；`DEBUG=true` 时 `GET /v1/diagnostics/resources` | 服务级直接用 `nvidia-smi`；单进程峰值用新脚本的 `vram_mib` |
| 吞吐 | `scripts/evaluate-stream-metrics.py`（读逐秒轮询 `GET /v1/tasks/{id}` 的记录，需要 `DEBUG=true` 才有 `stats.stream`）；文件任务事件里的 `processed_frames / elapsed_seconds` | 实时流用已有脚本；文件管线用新脚本的 `fps` |
| 提交信息里的 `bench/live_profile.py` | 不在仓库里 | 不能作为评审可复现的依据 |

新脚本做的事：

- `dump`：在一个新进程里按常驻子进程的顺序做“核验权重 → 加载 → 一次预热推理”并分别计时，然后对每个视频走真实文件管线 `process_video`（NVDEC → 检测 → 跟踪 → 遮挡 → NVENC），在遮挡函数入口（GPU 是 `cuda_frames.masked_planes`，CPU 是 `redaction.redact`）记下每一帧最终用来遮挡的框，前瞻回填的框已包含在内。只用 main 也有的接口，同一份脚本文件可以对两个版本的镜像运行。
- 后端由脚本显式指定（GPU 默认 `quality_yolo`，CPU 默认 `quality`），不继承容器里的 `DETECTION_BACKEND` 和 `DEBUG`。
- 输出 `<目录>/<视频名>.boxes.jsonl`（每帧一行）和 `<目录>/summary.json`。
- `diff`：两个目录逐帧逐框比较，结论为 `identical`（浮点坐标完全相同）、`subpixel`（坐标有差但遮挡的像素矩形相同）、`different`（遮挡像素不同或帧数不同）；只有 `identical` 退出码为 0。

## 4. 测试服务器上的步骤

约束：只用测试环境（`bash scripts/deploy-server.sh --env test <分支>`，不用 `--env prod`）；只用一张卡，卡号由环境变量给出；两个版本用同一张卡、同一批视频、同一个脚本文件；测量期间这张卡上没有别的任务。地址一律用变量，不写进文件。

### 4.0 准备和核对（每个版本部署前后都做）

```bash
cd <服务器上的仓库目录>
export GPU_DEVICE_ID=7          # shell 变量优先于 .env.compose.test 的同名项；两个版本必须用同一个值
unset DETECTION_BACKEND GPU_OUTPUT_THREAD CPU_OUTPUT_THREAD INFERENCE_THREADS OPENCV_THREADS \
      LITE_GEN1_MIN_SIDE FILE_ENCODER_PRESET
# 期望没有任何输出；有 DETECTION_BACKEND / LITE_* / GPU_OUTPUT_THREAD 行就先注释掉
grep -nE '^(DETECTION_BACKEND|LITE_|GPU_OUTPUT_THREAD|CPU_OUTPUT_THREAD|INFERENCE_THREADS|OPENCV_THREADS)' .env.compose.test
tdc=(docker-compose --env-file .env.compose.test -p vision-shield-test
     -f compose.yaml -f compose.gpu.yaml -f compose.test.yaml)
```

如果 `.env.compose.test` 里已经写了这张卡的 UUID，就不要再 `export`，保持原值。用卡号时注意：流 worker 在测试环境是 `count: all` + `CUDA_VISIBLE_DEVICES`，CUDA 默认枚举顺序不保证等于 `nvidia-smi` 的卡号，部署后用 `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv` 确认进程确实落在目标卡上。

部署后核对实际后端（表第 7 行）：

```bash
"${tdc[@]}" config | grep -n 'DETECTION_BACKEND'      # file-worker、stream-worker 都应是 quality_yolo
for c in $("${tdc[@]}" ps -q file-worker stream-worker); do
  docker exec "$c" sh -c 'echo "$HOSTNAME $DETECTION_BACKEND $INFERENCE_DEVICE gpu_output_thread=$GPU_OUTPUT_THREAD"'
done
```

### 4.1 把脚本和输出目录放进 `/data`（一次）

脚本在 main 的工作树里不存在，所以趁本分支检出时复制到媒体目录，之后两个版本都从那里运行。目录由容器用户创建，避免权限问题。

```bash
bash scripts/deploy-server.sh --env test feat/lite-backend    # 需包含本方案的提交
"${tdc[@]}" run --rm --no-deps file-worker mkdir -p /data/regression-008/tools
"${tdc[@]}" run --rm --no-deps -T file-worker sh -c 'cat > /data/regression-008/tools/dbr.py' \
  < scripts/default-backend-regression.py
VIDEOS=(/data/replay/rfm-01.mp4 /data/replay/rfm-02.mp4 /data/replay/rfm-03.mp4 "/data/replay/<4K样例>.mp4")
```

视频须是 H.264 的 MP4，路径按测试环境 `MEDIA_DIR` 下的实际位置改。把 640 级和 4K 放在同一次运行里、顺序固定，这样同一个进程会依次遇到两种以上整帧分辨率，能测到表第 2 行。

### 4.2 逐帧遮挡框、冷启动、单进程显存、文件管线帧率（每个版本）

定义一个函数，`$1` 是标签。每个版本跑两遍，用来给出同版本自身的波动。

```bash
dbr_dump() {   # 用法：dbr_dump <标签>
  "${tdc[@]}" run --rm --no-deps file-worker python /data/regression-008/tools/dbr.py dump "${VIDEOS[@]}" \
    --output "/data/regression-008/$1-file" --label "$1-file"
  "${tdc[@]}" run --rm --no-deps file-worker python /data/regression-008/tools/dbr.py dump "${VIDEOS[@]}" \
    --output "/data/regression-008/$1-live" --label "$1-live" --detection-interval 3
  "${tdc[@]}" run --rm --no-deps file-worker python /data/regression-008/tools/dbr.py dump "${VIDEOS[@]}" \
    --output "/data/regression-008/$1-tmpl3" --label "$1-tmpl3" --detection-interval 3 --tracking template
}
```

三种调度分别对应：文件任务默认（间隔 1 + template）、实时流默认（间隔 3 + flow，含车牌前瞻）、表第 4 行改动的组合（间隔 3 + template）。

```bash
# 本分支（4.1 已部署）
dbr_dump branch-1; dbr_dump branch-2
# main
bash scripts/deploy-server.sh --env test main
#   重做 4.0 的核对
dbr_dump main-1; dbr_dump main-2
```

`compose.test.yaml` 的注释提到 580 驱动下单卡映射的容器硬解会失败，所以测试环境的流 worker 改成了映射全部显卡。如果 `file-worker` 的一次性容器在 NVDEC 上报错，把上面三条命令里的 `file-worker` 换成 `stream-worker` 再跑（要求 `cuda-mps` 在运行；这时进程是 MPS 客户端，两个版本必须用同一种方式）。

测量时这张卡上不能有流任务或文件任务在跑。常驻 worker 空闲时占的显存是常量，会被 `baseline` 扣掉；想要更干净的读数可以先 `"${tdc[@]}" stop file-worker stream-worker`，测完再 `"${tdc[@]}" start cuda-mps file-worker stream-worker`（只在测试项目上）。

逐框对比（`diff` 不需要 GPU，在任一版本的容器里跑都行）：

```bash
dbr_diff() {    # 用法：dbr_diff <目录A> <目录B>
  "${tdc[@]}" run --rm --no-deps file-worker python /data/regression-008/tools/dbr.py diff \
    "/data/regression-008/$1" "/data/regression-008/$2" --output "/data/regression-008/diff-$1-vs-$2.json"
  echo "exit=$?"
}
for s in file live tmpl3; do
  dbr_diff main-1-$s main-2-$s        # 同版本对照：先确认 main 自己两遍是否逐框一致
  dbr_diff branch-1-$s branch-2-$s    # 同版本对照：本分支
  dbr_diff main-1-$s branch-1-$s      # 正式对比
done
```

各项读数的位置：

| 指标 | 文件 | 字段 |
|---|---|---|
| 两份结果确实来自不同代码 | 两边 `summary.json` | `package_sha256` 不同；同版本两遍应相同 |
| 逐帧遮挡框 | `<视频名>.boxes.jsonl` | 每行 `frame`、`size`、`boxes` |
| 逐框差异 | `diff-*.json` | `verdict`、`identical_frames`、`subpixel_frames`、`different_frames`、`only_first` / `only_second`（只在一边出现的框数）、`max_matched_delta`（配对框的最大坐标差，像素）、`changed_pixels`、`examples`（前 20 个不同的帧） |
| 冷启动 | `summary.json` | `startup.verify_seconds`、`model_load_seconds`（预录图的耗时在这里）、`warmup_seconds`、`total_seconds` |
| 预录是否发生 | `summary.json` | `plate_graphs.after_startup`：main 预期 1，本分支预期 19；`at_end`：main 最多 2，本分支最多 21；`stats`（只有本分支有）里的 `eager` 是没走图的次数 |
| 单进程显存 | `summary.json` | `vram_mib.baseline`（建 CUDA 上下文前整卡已用）、`after_startup`、`peak`、`peak_above_baseline`（整卡口径，含 ORT、NVDEC、NVENC）；`torch_peak_allocated` / `torch_peak_reserved`（只含 PyTorch 分配器，CUDA Graph 的池在这里） |
| 文件管线帧率 | `summary.json` | `videos[].fps` = `processed_frames / elapsed_seconds`，不含模型加载，含解码和编码 |
| 线程数 | `summary.json` | `torch_threads`、`opencv_threads`，两边都应是 4 / 2 |

`vram_mib.baseline` 为 `null` 表示容器里的 `nvidia-smi` 读不到唯一一张卡（看到多张卡时脚本会用 `GPU_DEVICE_ID` 去选），这时用宿主机在运行前后各记一次 `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_DEVICE_ID"` 代替。

### 4.3 服务级启动时间和显存（每个版本，部署完成且没有任务时）

```bash
for c in $("${tdc[@]}" ps -q file-worker stream-worker); do
  docker inspect -f '{{.Name}} started={{.State.StartedAt}}' "$c"
  docker logs --timestamps "$c" 2>&1 | grep -m1 '模型预检通过'
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_DEVICE_ID"
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader -i "$GPU_DEVICE_ID"
```

- 启动时间 = “模型预检通过”那行的时间戳减去容器 `StartedAt`，5 个 GPU worker（2 个文件 + 3 个流）各记一个。预检超时是 120 秒（`jobs/worker.py:21`），部署脚本等待 240 秒，预录后的启动时间要离这两个上限足够远。
- 测试环境 `.env.compose.test` 设 `DEBUG=true` 时，这行日志带 JSON；常驻子进程的报告里有 `model_load_seconds`、`warmup_seconds` 就直接抄，没有就只用时间戳差。两个版本的 `DEBUG` 必须相同。
- 空闲显存 = 全部 worker 预检通过、没有任务时的整卡已用。它是 5 个常驻进程之和，预录的增量会乘以进程数。
- 首次构建后的第一次启动含 cuDNN / ORT 的冷初始化，两个版本都用 `"${tdc[@]}" restart file-worker stream-worker` 后的第二次启动来比。

### 4.4 实时流吞吐和负载下显存（每个版本）

需要测试环境 `DEBUG=true`（否则 `stats.stream` 不返回）。`$API` 是测试 API 的地址，`$SRC` 是回放源的 RTSP 地址，只放在 shell 变量里。

```bash
LABEL=main    # 或 branch
ID=$(curl -fsS -X POST "$API/v1/stream-tasks" -H 'Content-Type: application/json' -d "{\"url\":\"$SRC\"}" \
     | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
( for i in $(seq 120); do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_DEVICE_ID"; sleep 5
  done > "vram-$LABEL.txt" ) &
for i in $(seq 600); do
  curl -fsS "$API/v1/tasks/$ID" \
    | python3 -c 'import json,sys,time; print(json.dumps(dict(unix=time.time(), task=json.load(sys.stdin))))'
  sleep 1
done > "live-$LABEL.jsonl"
wait
curl -fsS -X PATCH "$API/v1/tasks/$ID" -H 'Content-Type: application/json' -d '{"desired_state":"stopped"}'
python3 scripts/evaluate-stream-metrics.py "live-$LABEL.jsonl" "live-$LABEL.report.json"
sort -n "vram-$LABEL.txt" | tail -1      # 负载下整卡显存峰值（MiB）
```

- 不带请求头就是实时流默认调度（间隔 3 + flow）。
- 帧率读 `live-$LABEL.report.json` 的 `attempts[].ten_second_windows[].fps` 和 `fps_per_second`，延迟读 `latency_seconds`；`evidence_errors` 非空（丢帧、序号缺失等）的那次不算数。
- 1 路、2 路、3 路各测一轮，源和路数两个版本保持一致；多路时每个任务各自轮询。
- 实时流受到源帧率封顶，跟得上源的场景看不出提速，所以 4.2 的文件管线帧率和这里的结果要一起看。
- 实时流两次运行的输入帧不保证逐帧对齐，遮挡框的逐框对比只以 4.2 的离线结果为准。

## 5. 单元回归（本机，无 GPU，已执行）

在工作树根目录、Git Bash 里逐个文件执行，解释器是主检出的 `.venv`，`PYTHONPATH=src` 指向本工作树：

```bash
PYTHONPATH=src <主检出>/.venv/Scripts/python.exe -m pytest tests/unit/<文件> -q
```

2026-12-14 在 `37f747f` 加本方案改动上的结果：

| 文件 | 覆盖表中哪一行 | 结果 |
|---|---|---|
| `test_default_backend_regression.py` | 新脚本：记录不改像素、逐框对比、不继承环境里的后端、显存基线选卡 | 6 passed |
| `test_plate_graph_shapes.py` | 2（准入规则、19 种尺寸） | 2 passed |
| `test_plate_graph.py` | 2、3 | 2 passed, 3 warnings |
| `test_detection_cadence.py` | 4（重置帧立即检测，template / flow） | 14 passed |
| `test_redaction.py` | 4、5 | 3 passed |
| `test_fast_backend.py` | 6（线程默认 4 / 2，显式值生效） | 5 passed |
| `test_detector_selection.py` | 6、13 | 2 passed |
| `test_stream_cuda_path.py` | 8（默认串行路径与输出线程路径的帧序、时钟、失败关闭） | 63 passed |
| `test_live_diagnostics.py` | 11 | 6 passed |
| `test_model_preflight.py` | 13 | 22 passed |
| `test_config.py` | 13（默认值） | 25 passed |

这些测试都用假模型，在 CPU 上跑。它们不录制真实的 CUDA Graph，不能证明第 1～3 行的遮挡框一致、启动时间或显存。没有跑整套测试，也没有跑标了 integration 的测试。

## 6. 结果记录（2026-12-14 实测）

环境：测试服务器 RTX 5090，驱动 580.173.02，测量卡 3 号（`GPU_DEVICE_ID` 写的是这张卡的 UUID；7 号卡当天被别的任务占满）。镜像 `vision-shield-test:cu130`。main 提交 `d023531`，分支提交 `a9ac75a`（`fix/pr2-business-compat`，含本方案全部修复）。`DEBUG=false`。两个版本用同一张卡、同一批视频（`rfm-01/02/03` 为 640×480 / 960×268，4K 样例为 3840×1080、297 帧）、同一个脚本文件，脚本里显式指定 `quality_yolo`。卡上同时有其他用户的常驻进程（约 12 GB，全程不变），会让帧率有波动，显存读数已按 `baseline` 扣除。

**环境偏差（两个版本相同）**：测试环境的 file-worker 是单卡映射，580 驱动下容器内 NVDEC 硬解失败（`InvalidDataError`）。main 的测试环境因此跑不了任何离线视频，这是 main 本身就有的问题。本分支的 `compose.test.yaml` 已经给 file-worker 换成和 stream-worker 一样的整卡映射加 `CUDA_VISIBLE_DEVICES`。这次两个版本都额外叠加了一份内容相同的 compose 覆盖文件（只改 file-worker 的设备映射），main 因此也能硬解；对本分支它不改变任何东西。

遮挡框（`diff` 的 `verdict` / 不同帧数 / `changed_pixels`，4 个视频合计 5175 帧）：

| 调度 | main-1 对 main-2 | branch-1 对 branch-2 | main-1 对 branch-1 |
|---|---|---|---|
| 文件默认（间隔 1 + template） | identical / 0 / 0 | identical / 0 / 0 | **identical / 0 / 0** |
| 实时流默认（间隔 3 + flow） | identical / 0 / 0 | identical / 0 / 0 | **identical / 0 / 0** |
| 间隔 3 + template | identical / 0 / 0 | identical / 0 / 0 | different / 80 / 13162 |

间隔 3 + template 的 80 帧：rfm-01 有 72 帧（26 帧亚像素、多 9 个框、配对框最大差 8.4 像素），4K 样例有 8 帧（各多 1 个框）；rfm-02、rfm-03 逐框一致。`only_first` 全为 0，即本分支没有丢掉 main 任何一个框，只多不少，与表第 4 行（切场景后立即重检）的预期一致。

冷启动、显存、文件管线帧率（`summary.json`，两遍用“/”隔开；显存单位 MiB）：

| 项目 | main | 本分支 |
|---|---|---|
| `startup.model_load_seconds` | 1.5～1.8 | 4.5～6.0（含预录 19 种图） |
| `startup.warmup_seconds` | 2.0～2.2 | 0.7～1.1 |
| `startup.total_seconds` | 15.2～15.6 | 15.6～19.8 |
| `plate_graphs.after_startup` / `at_end` | 1 / 2 | 19 / 21 |
| `vram_mib.after_startup` − `baseline` | 1522 | 1807（+285） |
| `vram_mib.peak_above_baseline` | 文件 3539 / 3571，流 3735 / 3791，tmpl3 3449 / 3481 | 文件 3657 / 3665，流 3819 / 3725，tmpl3 3565 / 3571 |
| `vram_mib.torch_peak_reserved` | 文件 1238，流 1400，tmpl3 1242 | 文件 1222，流 1326，tmpl3 1222 |
| `fps` rfm-01 / 02 / 03 / 4K（文件默认） | 29.6/27.5/26.1/10.2，27.4/22.8/20.7/10.1 | 31.3/28.4/29.3/10.1，22.2/21.4/21.2/9.3 |
| `fps` rfm-01 / 02 / 03 / 4K（间隔 3 + flow） | 31.0/24.4/28.2/12.1，30.8/22.1/30.2/12.9 | 27.1/27.6/29.4/11.4，26.4/24.5/19.8/11.2 |
| 线程数（torch / OpenCV） | 4 / 2 | 4 / 2 |

`package_sha256`：main 两遍都是 `cdccd134…`，本分支两遍都是 `8db941bb…`，确认两边是不同的代码。本分支 `stats.eager`：文件默认 297、实时流默认 154、tmpl3 100，都出现在 4K 样例上（整帧 Gen1 不在预录的 19 种尺寸里，走 eager）。

服务级（`restart` 后第二次启动，全部 worker 空闲）：

| 项目 | main | 本分支（quality_yolo） | 本分支（lite，参考） |
|---|---|---|---|
| 5 个 GPU worker 启动到预检通过（秒） | 23.1 / 24.7 / 23.1 / 23.1 / 23.3 | 27.4 / 27.7 / 26.6 / 26.8 / 26.4 | 27.9 / 27.6 / 24.8 / 24.6 / 23.7 |
| 每个 worker 进程显存（MiB） | 1518 | 1802（+284） | 1278 |
| 空闲整卡显存（MiB，含其他用户约 12056） | 19697 | 21116（+1419） | 18497 |
| 实时流 1 / 2 / 3 路帧率、延迟、负载下显存峰值 | 未测 | 未测 | — |

- 每进程 +284 MiB × 5 = 1420 MiB，与空闲整卡差 1419 MiB 吻合。
- 启动时间离预检超时 120 秒、部署脚本 240 秒都很远。
- 实时流吞吐（4.4）这次没有测：需要两个版本都改 `DEBUG=true` 再各部署一次；实时流帧率受源帧率（25 fps）封顶，两边都跟得上源时看不出差别。吞吐以上面文件管线的帧率为准。

结论：

1. 默认后端在文件默认和实时流默认两种调度下逐框一致；同版本两遍也逐框一致，说明比较本身是确定的。
2. 间隔 3 + template 只多不少，是第 4 行有意的修复。
3. 代价是每个 GPU worker 多约 285 MiB 显存、启动多 3～4 秒，来自第 1 行 `_HalfPlate` 无开关预录 19 种 CUDA Graph。
4. 文件管线帧率两个版本的同版本波动（同一视频两遍相差最多约 30%）大于版本间差异，不能下“变快”或“变慢”的结论。

## 7. 怎么判读

- 先看同版本对照。main 自己两遍如果不是 `identical`，说明管线本身有不确定性，main 对分支的差异要减去这部分再解释。
- 文件默认、实时流默认两种调度：预期 `identical`。出现 `subpixel` 或 `different` 时，按 `examples` 里的帧号回看，判断是否来自图回放与 eager 的数值差（表第 1、2 行）；不能解释就不能说“默认后端遮挡不变”。
- 间隔 3 + template：预期 `different`，且只多不少（`only_second` > 0、`only_first` = 0），不同的帧集中在切场景处。这是表第 4 行有意的修复，PR 描述里要写明。
- 启动和显存：预期本分支更高。把每进程增量乘以 5 个 GPU 进程，与空闲整卡显存的差对一下，两种口径应大致吻合。
- 吞吐：预期本分支不低于 main；4.2 里第二种及之后的分辨率上差距应更明显（表第 2 行）。
