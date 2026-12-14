# main 与 DETECTION_BACKEND=lite 业务兼容回归报告

用例 38 个，结论分布：一致 26，一致（差异属 main 自身波动） 1，不一致 10，未执行 1。
遮挡框/像素/字节允许不同，不参与判定，见第 4 节；动态值按含义比较，规则见第 4 节开头。
main 对照轮：`main-nvdecfail.json`（提交 d02353121c2fdcb5961d772043832e0f92f53754，开始 2026-12-14T03:06:53+00:00），用来识别 main 自己两次运行就不同的字段。

## 1. 部署事实

| 项 | main | lite |
|---|---|---|
| 部署提交 SHA | d02353121c2fdcb5961d772043832e0f92f53754 | a9ac75ad1a1ea35fc8d76b789faa16117b98ee9f |
| 部署分支/引用 | main | fix/pr2-business-compat |
| 回归工具提交 SHA | a9ac75ad1a1ea35fc8d76b789faa16117b98ee9f | a9ac75ad1a1ea35fc8d76b789faa16117b98ee9f |
| 期望后端 | quality_yolo | lite |
| API 地址（脱敏） | <API> | <API> |
| 开始时间(UTC) | 2026-12-14T05:05:48+00:00 | 2026-12-14T06:32:47+00:00 |
| 素材清单 sha256 | e886bebace34db66811fdc999c77a1812b864b50ff59452cba69e9e2ad3f035d | e886bebace34db66811fdc999c77a1812b864b50ff59452cba69e9e2ad3f035d |
| 可选证据通道 | {'amqp': True, 'docker': True, 'redis': True, 'media_dir': True, 'rtsp_sources': 3, 'file_slots': 2, 'stream_slots': 3} | {'amqp': True, 'docker': True, 'redis': True, 'media_dir': True, 'rtsp_sources': 3, 'file_slots': 2, 'stream_slots': 3} |
| 结束时间(UTC) | 2026-12-14T05:32:53+00:00 | 2026-12-14T06:59:37+00:00 |
| 队列中非本轮通知条数 | 0 | 0 |
| 健康接口 | {'/health/live': {'status': 200, 'body': {'status': 'alive'}}, '/health/ready': {'status': 200, 'body': {'status': 'ready'}}} | {'/health/live': {'status': 200, 'body': {'status': 'alive'}}, '/health/ready': {'status': 200, 'body': {'status': 'ready'}}} |

### 1.1 运行时后端证明

**main：成立**（期望 quality_yolo）

| 检查项 | 实际值 | 通过 |
|---|---|---|
| file-worker 环境 DETECTION_BACKEND | quality_yolo | 是 |
| file-worker 环境 INFERENCE_DEVICE | cuda | 是 |
| file-worker 环境 DEBUG | false | 是 |
| stream-worker 环境 DETECTION_BACKEND | quality_yolo | 是 |
| stream-worker 环境 INFERENCE_DEVICE | cuda | 是 |
| stream-worker 环境 DEBUG | false | 是 |
| file-worker 容器内预检 backend | quality_yolo | 是 |
| file-worker 预检 primary_face_providers | ['CUDAExecutionProvider'] | 是 |
| stream-worker 容器内预检 backend | quality_yolo | 是 |
| stream-worker 预检 primary_face_providers | ['CUDAExecutionProvider'] | 是 |

**lite：成立**（期望 lite）

| 检查项 | 实际值 | 通过 |
|---|---|---|
| file-worker 环境 DETECTION_BACKEND | lite | 是 |
| file-worker 环境 INFERENCE_DEVICE | cuda | 是 |
| file-worker 环境 DEBUG | false | 是 |
| stream-worker 环境 DETECTION_BACKEND | lite | 是 |
| stream-worker 环境 INFERENCE_DEVICE | cuda | 是 |
| stream-worker 环境 DEBUG | false | 是 |
| file-worker 容器内预检 backend | lite | 是 |
| file-worker 预检 lite_providers / lite_precision | ['CUDAExecutionProvider', 'CUDAExecutionProvider'] / fp16 | 是 |
| stream-worker 容器内预检 backend | lite | 是 |
| stream-worker 预检 lite_providers / lite_precision | ['CUDAExecutionProvider', 'CUDAExecutionProvider'] / fp16 | 是 |

### 1.2 生效配置差异（容器环境变量，口令类只比摘要）

| 服务 | 变量 | main | lite |
|---|---|---|---|
| api | GPU_OUTPUT_THREAD | <缺失> | true |
| file-worker | CPU_OUTPUT_THREAD | <缺失> | false |
| file-worker | DETECTION_BACKEND | quality_yolo | lite |
| file-worker | FAST_FACE_SIDE | <缺失> | 960 |
| file-worker | GPU_OUTPUT_THREAD | <缺失> | true |
| file-worker | INFERENCE_THREADS | <缺失> | 4 |
| file-worker | LITE_FACE_ACCEPT | <缺失> | 0.2 |
| file-worker | LITE_FACE_PAD | <缺失> | 0.25 |
| file-worker | LITE_FACE_SIDE | <缺失> | 960 |
| file-worker | LITE_FP16 | <缺失> | true |
| file-worker | LITE_GEN1_CONFIRM | <缺失> | 0.1 |
| file-worker | LITE_GEN1_MIN_SIDE | <缺失> | 1 |
| file-worker | LITE_GEN1_SIDE | <缺失> | 1920 |
| file-worker | LITE_GEN1_ZOOM | <缺失> | true |
| file-worker | LITE_PLATE_ACCEPT | <缺失> | 0.25 |
| file-worker | LITE_PLATE_CONFIRM | <缺失> | true |
| file-worker | LITE_PLATE_NATIVE_SIDE | <缺失> | 1280 |
| file-worker | LITE_PLATE_PAD_MIN_PX | <缺失> | 3 |
| file-worker | LITE_PLATE_PAD_Y | <缺失> | 0.15 |
| file-worker | LITE_PLATE_TILE | <缺失> | 960 |
| file-worker | OPENCV_THREADS | <缺失> | 2 |
| notifier | GPU_OUTPUT_THREAD | <缺失> | true |
| reconciler | GPU_OUTPUT_THREAD | <缺失> | true |
| stream-worker | CPU_OUTPUT_THREAD | <缺失> | false |
| stream-worker | DETECTION_BACKEND | quality_yolo | lite |
| stream-worker | FAST_FACE_SIDE | <缺失> | 960 |
| stream-worker | GPU_OUTPUT_THREAD | <缺失> | true |
| stream-worker | INFERENCE_THREADS | <缺失> | 4 |
| stream-worker | LITE_FACE_ACCEPT | <缺失> | 0.2 |
| stream-worker | LITE_FACE_PAD | <缺失> | 0.25 |
| stream-worker | LITE_FACE_SIDE | <缺失> | 960 |
| stream-worker | LITE_FP16 | <缺失> | true |
| stream-worker | LITE_GEN1_CONFIRM | <缺失> | 0.1 |
| stream-worker | LITE_GEN1_MIN_SIDE | <缺失> | 1 |
| stream-worker | LITE_GEN1_SIDE | <缺失> | 1920 |
| stream-worker | LITE_GEN1_ZOOM | <缺失> | true |
| stream-worker | LITE_PLATE_ACCEPT | <缺失> | 0.25 |
| stream-worker | LITE_PLATE_CONFIRM | <缺失> | true |
| stream-worker | LITE_PLATE_NATIVE_SIDE | <缺失> | 1280 |
| stream-worker | LITE_PLATE_PAD_MIN_PX | <缺失> | 3 |
| stream-worker | LITE_PLATE_PAD_Y | <缺失> | 0.15 |
| stream-worker | LITE_PLATE_TILE | <缺失> | 960 |
| stream-worker | OPENCV_THREADS | <缺失> | 2 |

## 2. 用例对照表

| 用例 | main 实际结果 | 启用 lite 后实际结果 | 是否一致 | 证据 |
|---|---|---|---|---|
| DEP-01 部署事实与运行时后端证明（cross/normal） | ready=200，worker 后端 {'file-worker': 'quality_yolo', 'stream-worker': 'quality_yolo'}，预检 {'file-worker': 'quality_yolo', 'stream-worker': 'quality_yolo'} | ready=200，worker 后端 {'file-worker': 'lite', 'stream-worker': 'lite'}，预检 {'file-worker': 'lite', 'stream-worker': 'lite'} | 不一致 | `main.json` / `lite.json` → cases["DEP-01"]；比较 25 项，差异 2 项，遮挡相关排除 0 项 |
| API-01 同步接口参数与错误码矩阵（图片/视频/流）（cross/failure） | 50 条请求；状态码分布 {"200": 2, "400": 1, "404": 5, "413": 2, "422": 40, "None": 1}；意外接受 ['query.unknown'] | 50 条请求；状态码分布 {"200": 2, "400": 1, "404": 5, "413": 2, "422": 40, "None": 1}；意外接受 ['query.unknown'] | 一致 | `main.json` / `lite.json` → cases["API-01"]；比较 451 项，差异 0 项，遮挡相关排除 0 项 |
| API-02 上传中途断开与请求读超时（cross/interrupt） | 中途断开后无新任务=True，就绪 200；静默请求 408 None | 中途断开后无新任务=True，就绪 200；静默请求 408 None | 一致 | `main.json` / `lite.json` → cases["API-02"]；比较 6 项，差异 0 项，遮挡相关排除 0 项 |
| IMG-01 上传 JPEG 人脸图（默认 solid）全流程（image/normal） | first：202→succeeded seq=3，结果 JPEG [1080, 1920]，通知 1 条；repeat：202→succeeded seq=3，结果 JPEG [1080, 1920]；终态后重放同 id=True；同图重复输出一致=True；成功后取消 409 | first：202→succeeded seq=3，结果 JPEG [1080, 1920]，通知 1 条；repeat：202→succeeded seq=3，结果 JPEG [1080, 1920]；终态后重放同 id=True；同图重复输出一致=True；成功后取消 409 | 一致 | `main.json` / `lite.json` → cases["IMG-01"]；比较 187 项，差异 0 项，遮挡相关排除 8 项 |
| IMG-02 上传无目标 PNG，不带任何可选头（image/normal） | plain：202→succeeded seq=3，结果 PNG [320, 240] | plain：202→succeeded seq=3，结果 PNG [320, 240] | 一致 | `main.json` / `lite.json` → cases["IMG-02"]；比较 67 项，差异 0 项，遮挡相关排除 4 项 |
| IMG-03 URL 方式提交车牌 JPEG（mosaic）与 PNG（image/normal） | url_plain_png：202→succeeded seq=3，结果 PNG [320, 240]，通知 1 条；url_plate_mosaic：202→succeeded seq=3，结果 JPEG [600, 482]，通知 1 条 | url_plain_png：202→succeeded seq=3，结果 PNG [320, 240]，通知 1 条；url_plate_mosaic：202→succeeded seq=3，结果 JPEG [600, 482]，通知 1 条 | 一致 | `main.json` / `lite.json` → cases["IMG-03"]；比较 150 项，差异 0 项，遮挡相关排除 8 项 |
| IMG-04 EXIF 方向、颜色模式与极端尺寸（image/normal） | exif6.jpg：202→succeeded seq=3，结果 JPEG [482, 600]；cmyk.jpg：202→succeeded seq=3，结果 JPEG [600, 482]；tiny.png：202→succeeded seq=3，结果 PNG [1, 1]；narrow.png：202→succeeded seq=3，结果 PNG [16, 4000]；progressive.jpg：202→succeeded seq=3，结果 JPEG [600, 482]；gray.png：202→succeeded seq=3，结果 PNG [600, 482]；palette.png：202→succeeded seq=3，结果 PNG [600, 482]；rgba.png：202→succeeded seq=3，结果 PNG [600, 482] | exif6.jpg：202→succeeded seq=3，结果 JPEG [482, 600]；cmyk.jpg：202→succeeded seq=3，结果 JPEG [600, 482]；progressive.jpg：202→succeeded seq=3，结果 JPEG [600, 482]；narrow.png：202→succeeded seq=3，结果 PNG [16, 4000]；tiny.png：202→succeeded seq=3，结果 PNG [1, 1]；gray.png：202→succeeded seq=3，结果 PNG [600, 482]；palette.png：202→succeeded seq=3，结果 PNG [600, 482]；rgba.png：202→succeeded seq=3，结果 PNG [600, 482] | 一致 | `main.json` / `lite.json` → cases["IMG-04"]；比较 536 项，差异 0 项，遮挡相关排除 32 项 |
| IMG-05 像素上限边界（恰好 4000 万与超出）（image/failure） | px40m-over.png：202→failed/processing_failed seq=3；px40m.png：202→succeeded seq=3，结果 PNG [8000, 5000] | px40m-over.png：202→failed/processing_failed seq=3；px40m.png：202→succeeded seq=3，结果 PNG [8000, 5000] | 一致 | `main.json` / `lite.json` → cases["IMG-05"]；比较 135 项，差异 0 项，遮挡相关排除 4 项 |
| IMG-06 幂等重放与冲突（图片、视频）（image/normal） | original：202→succeeded seq=3，结果 JPEG [1080, 1920]，通知 1 条；处理中重放同 id=True，终态后同 id=True，换文件 409，换模式 409 | original：202→succeeded seq=3，结果 JPEG [1080, 1920]，通知 1 条；处理中重放同 id=True，终态后同 id=True，换文件 409，换模式 409 | 一致 | `main.json` / `lite.json` → cases["IMG-06"]；比较 188 项，差异 0 项，遮挡相关排除 4 项 |
| IMG-07 20 张图片并发、列表与批量查询（image/normal） | 终态 {'succeeded': 20}，sequence {'3': 20}，同时处理≤槽位=True，query items=20 | 终态 {'succeeded': 20}，sequence {'3': 20}，同时处理≤槽位=True，query items=20 | 一致 | `main.json` / `lite.json` → cases["IMG-07"]；比较 10 项，差异 0 项，遮挡相关排除 0 项 |
| IMG-08 损坏图片失败后紧跟正常图片（常驻进程回收与冷加载）（image/failure） | corrupt1：202→failed/processing_failed seq=3，通知 1 条；corrupt2：202→failed/processing_failed seq=3，通知 1 条；good_after1：202→succeeded seq=3，结果 JPEG [1080, 1920]；good_after2：202→succeeded seq=3，结果 JPEG [1080, 1920] | corrupt1：202→failed/processing_failed seq=3，通知 1 条；corrupt2：202→failed/processing_failed seq=3，通知 1 条；good_after2：202→succeeded seq=3，结果 JPEG [1080, 1920]；good_after1：202→succeeded seq=3，结果 JPEG [1080, 1920] | 一致 | `main.json` / `lite.json` → cases["IMG-08"]；比较 286 项，差异 0 项，遮挡相关排除 8 项 |
| IMG-09 不支持的图片格式与类型不符（image/failure） | image.gif：202→failed/processing_failed seq=3；image.bmp：202→failed/processing_failed seq=3；image.webp：202→failed/processing_failed seq=3；video.mp4：202→failed/processing_failed seq=3 | image.gif：202→failed/processing_failed seq=3；image.bmp：202→failed/processing_failed seq=3；video.mp4：202→failed/processing_failed seq=3；image.webp：202→failed/processing_failed seq=3 | 一致 | `main.json` / `lite.json` → cases["IMG-09"]；比较 272 项，差异 0 项，遮挡相关排除 0 项 |
| FILE-10 URL 来源异步失败（404、重定向到非白名单、超限）（image/failure） | video_404：202→failed/source_unreachable seq=3，通知 1 条；image_404：202→failed/source_unreachable seq=3，通知 1 条；redirect_loopback：202→failed/source_not_allowed seq=3，通知 1 条；image_over_limit：202→failed/media_too_large seq=3，通知 1 条 | image_404：202→failed/source_unreachable seq=3，通知 1 条；video_404：202→failed/source_unreachable seq=3，通知 1 条；image_over_limit：202→failed/media_too_large seq=3，通知 1 条；redirect_loopback：202→failed/source_not_allowed seq=3，通知 1 条 | 一致 | `main.json` / `lite.json` → cases["FILE-10"]；比较 304 项，差异 0 项，遮挡相关排除 0 项 |
| FILE-11 排队中取消（图片与视频）（image/interrupt） | queued_image：202→cancelled seq=2，通知 1 条；queued_video：202→cancelled seq=2，通知 1 条；long0：202→cancelled seq=4，通知 1 条；long1：202→cancelled seq=4，通知 1 条 | queued_image：202→cancelled seq=2，通知 1 条；queued_video：202→cancelled seq=2，通知 1 条；long0：202→cancelled seq=4，通知 1 条；long1：202→cancelled seq=4，通知 1 条 | 不一致 | `main.json` / `lite.json` → cases["FILE-11"]；比较 430 项，差异 2 项，遮挡相关排除 0 项 |
| FILE-12 下载阶段取消（慢速 URL 源）（image/interrupt） | slow_download：202→cancelled seq=4，通知 1 条 | slow_download：202→cancelled seq=4，通知 1 条 | 一致 | `main.json` / `lite.json` → cases["FILE-12"]；比较 97 项，差异 0 项，遮挡相关排除 0 项 |
| FILE-13 取消与完成竞态（按允许集合比较）（image/interrupt） | 不变量成立=True；分布 {'200->cancelled': 8} | 不变量成立=True；分布 {'200->cancelled': 6, '202->cancelled': 2} | 一致 | `main.json` / `lite.json` → cases["FILE-13"]；比较 1 项，差异 0 项，遮挡相关排除 0 项 |
| FILE-14 处理中强杀全部 file-worker：worker_lost 与无 worker 时创建（video/failure） | killed：202→failed/worker_lost seq=3，通知 1 条；after_restart：202→succeeded seq=3，结果 JPEG [1080, 1920]；无 worker 创建 503 dependency_unavailable，就绪恢复 20.3s | killed：202→failed/worker_lost seq=3，通知 1 条；after_restart：202→succeeded seq=3，结果 JPEG [1080, 1920]；无 worker 创建 503 dependency_unavailable，就绪恢复 24.4s | 一致 | `main.json` / `lite.json` → cases["FILE-14"]；比较 162 项，差异 0 项，遮挡相关排除 4 项 |
| FILE-15 优雅重启 file-worker（SIGTERM）时的在途文件任务（video/interrupt） | video_inflight：202→failed/worker_lost seq=3，通知 1 条；download_inflight：202→failed/worker_lost seq=3，通知 1 条；after_restart：202→succeeded seq=3，结果 PNG [64, 48] | video_inflight：202→failed/worker_lost seq=3，通知 1 条；download_inflight：202→failed/worker_lost seq=3，通知 1 条；after_restart：202→succeeded seq=3，结果 PNG [64, 48] | 一致 | `main.json` / `lite.json` → cases["FILE-15"]；比较 219 项，差异 0 项，遮挡相关排除 4 项 |
| VID-01 上传 4K 宽幅视频，默认参数（video/normal） | video：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]，通知 1 条；帧数一致=True，PTS 一致=True | video：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]，通知 1 条；帧数一致=True，PTS 一致=True | 一致 | `main.json` / `lite.json` → cases["VID-01"]；比较 96 项，差异 0 项，遮挡相关排除 2 项 |
| VID-02 带 AAC 音轨的视频：音频原样复制（video/normal） | audio：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | audio：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 一致 | `main.json` / `lite.json` → cases["VID-02"]；比较 70 项，差异 0 项，遮挡相关排除 2 项 |
| VID-03 可变帧率视频：逐帧时间戳保持（video/normal） | vfr：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | vfr：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 一致 | `main.json` / `lite.json` → cases["VID-03"]；比较 70 项，差异 0 项，遮挡相关排除 2 项 |
| VID-04 URL 提交（mosaic）与调度头组合（video/normal） | url_mosaic：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；interval3_flow：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；interval3_template：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | url_mosaic：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；interval3_flow：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；interval3_template：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 不一致 | `main.json` / `lite.json` → cases["VID-04"]；比较 210 项，差异 1 项，main 自身波动 1 项，遮挡相关排除 6 项 |
| VID-05 多分辨率与软解路径连续处理（video/normal） | res640.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [640, 360]；res1280.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [1280, 720]；yuv444.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [1920, 540]；video.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | res640.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [640, 360]；res1280.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [1280, 720]；yuv444.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [1920, 540]；video.mp4：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 一致 | `main.json` / `lite.json` → cases["VID-05"]；比较 280 项，差异 0 项，遮挡相关排除 8 项 |
| VID-06 3 个视频 2 个 file-worker 并发调度（video/normal） | video0：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；video1：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；video2：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；同时处理≤槽位=True，第三个等待=True | video0：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；video1：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；video2：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；同时处理≤槽位=True，第三个等待=True | 不一致 | `main.json` / `lite.json` → cases["VID-06"]；比较 212 项，差异 1 项，main 自身波动 1 项，遮挡相关排除 6 项 |
| VID-07 损坏 MP4 失败、处理中杀媒体子进程，随后正常视频成功（video/failure） | garbage：202→failed/processing_failed seq=3，通知 1 条；truncated：202→failed/processing_failed seq=3，通知 1 条；good_after_corrupt：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；child_killed_task：202→failed/processing_failed seq=3，通知 1 条；good_after_kill：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | truncated：202→failed/processing_failed seq=3，通知 1 条；garbage：202→failed/processing_failed seq=3，通知 1 条；good_after_corrupt：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；child_killed_task：202→failed/processing_failed seq=3，通知 1 条；good_after_kill：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 一致 | `main.json` / `lite.json` → cases["VID-07"]；比较 370 项，差异 0 项，遮挡相关排除 4 项 |
| VID-08 不支持的容器、轨道和超限（video/failure） | clip.mkv：202→failed/processing_failed seq=3；clip.mov：202→failed/processing_failed seq=3；two-video.mp4：202→failed/processing_failed seq=3；mp2-audio.mp4：202→failed/processing_failed seq=3；long-duration.mp4：202→failed/processing_failed seq=3；wide.mp4：202→failed/processing_failed seq=3；garbage.mp4：202→failed/processing_failed seq=3 | clip.mkv：202→failed/processing_failed seq=3；clip.mov：202→failed/processing_failed seq=3；two-video.mp4：202→failed/processing_failed seq=3；mp2-audio.mp4：202→failed/processing_failed seq=3；long-duration.mp4：202→failed/processing_failed seq=3；wide.mp4：202→failed/processing_failed seq=3；garbage.mp4：202→failed/processing_failed seq=3 | 不一致 | `main.json` / `lite.json` → cases["VID-08"]；比较 476 项，差异 2 项，遮挡相关排除 0 项 |
| VID-09 处理中取消视频，随后任务成功（video/interrupt） | cancelled：202→cancelled seq=4，通知 1 条；after1：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；after2：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | cancelled：202→cancelled seq=4，通知 1 条；after1：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]；after2：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080] | 一致 | `main.json` / `lite.json` → cases["VID-09"]；比较 237 项，差异 0 项，遮挡相关排除 4 项 |
| STR-01 默认建流→running→拉流播放→停止（stream/normal） | lifecycle：queued→connecting→running→stopped seq=5；重放同 id=True，冲突 409；拉流 h264，停止后可拉=False | lifecycle：queued→connecting→running→stopped seq=5；重放同 id=True，冲突 409；拉流 h264，停止后可拉=False | 一致（差异属 main 自身波动） | `main.json` / `lite.json` → cases["STR-01"]；比较 224 项，差异 0 项，main 自身波动 4 项，遮挡相关排除 0 项 |
| STR-02 参数组合与槽位：运行、排队、排队中停止、释放后接管（stream/normal） | interval1.lifecycle：queued→connecting→running→stopped seq=5；interval3_template.lifecycle：running→stopped seq=5；mosaic_bitrate.lifecycle：running→stopped seq=5；audio_off.lifecycle：queued→connecting→running→stopped seq=5；槽位 {'current': 3, 'queued': 2}，排队中停止 200，接管=True，audio_off 音轨 [] | interval1.lifecycle：queued→connecting→running→stopped seq=5；interval3_template.lifecycle：running→stopped seq=5；mosaic_bitrate.lifecycle：running→stopped seq=5；audio_off.lifecycle：queued→connecting→running→stopped seq=5；槽位 {'current': 3, 'queued': 2}，排队中停止 200，接管=True，audio_off 音轨 [] | 一致 | `main.json` / `lite.json` → cases["STR-02"]；比较 425 项，差异 0 项，遮挡相关排除 0 项 |
| STR-03 源不可达：退避重试与 recovering 中停止（stream/failure） | unreachable：queued→recovering→connecting→stopped seq=15 | unreachable：queued→recovering→connecting→stopped seq=15 | 不一致 | `main.json` / `lite.json` → cases["STR-03"]；比较 87 项，差异 1 项，遮挡相关排除 0 项 |
| STR-04 运行中断源、源卡住后恢复（stream/failure） | lifecycle：queued→connecting→running→recovering→stopped seq=21 | lifecycle：queued→connecting→running→recovering→stopped seq=21 | 不一致 | `main.json` / `lite.json` → cases["STR-04"]；比较 94 项，差异 2 项，遮挡相关排除 0 项 |
| STR-05 外部推流地址不可达（stream/failure） | unreachable_publish：queued→connecting→recovering→stopped seq=13 | unreachable_publish：queued→connecting→recovering→stopped seq=13 | 不一致 | `main.json` / `lite.json` → cases["STR-05"]；比较 114 项，差异 2 项，遮挡相关排除 0 项 |
| STR-06 刚建流即停止（排队/连接/暖机期间）（stream/interrupt） | 立即停止→stopped；连接中停止→stopped | 立即停止→stopped；连接中停止→stopped | 一致 | `main.json` / `lite.json` → cases["STR-06"]；比较 5 项，差异 0 项，遮挡相关排除 0 项 |
| STR-07 stream-worker 优雅重启与强杀：接管、无 worker 停止、不复活（stream/interrupt） | killed_task：queued→connecting→running→recovering→stopped seq=10；fresh：queued→connecting→running→stopped seq=5 | killed_task：queued→connecting→running→recovering→stopped seq=10；fresh：queued→connecting→running→stopped seq=5 | 不一致 | `main.json` / `lite.json` → cases["STR-07"]；比较 178 项，差异 3 项，遮挡相关排除 0 项 |
| STR-08 MediaMTX 重启后默认输出恢复（stream/failure） | lifecycle：queued→connecting→running→recovering→stopped seq=9 | lifecycle：queued→connecting→running→recovering→stopped seq=9 | 不一致 | `main.json` / `lite.json` → cases["STR-08"]；比较 75 项，差异 2 项，遮挡相关排除 0 项 |
| STR-09 长稳（可选，--long-seconds>0 时执行）（stream/normal） | - | - | 未执行 | `main.json` / `lite.json` → cases["STR-09"]；比较 0 项，差异 0 项，遮挡相关排除 0 项；main 未执行：未设置 --long-seconds；lite 未执行：未设置 --long-seconds |
| CTL-01 控制面中断：reconciler/notifier 停止、API 重启（cross/interrupt） | dispatch_after_reconciler：202→succeeded seq=3，结果 PNG [64, 48]，通知 1 条；video_across_api_restart：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]，通知 1 条；无 reconciler 保持排队=True，notifier 停止期间通知 0 条，未重跑=True | dispatch_after_reconciler：202→succeeded seq=3，结果 PNG [64, 48]，通知 1 条；video_across_api_restart：202→succeeded seq=3，结果 mov,mp4,m4a,3gp,3g2,mj2 [3840, 1080]，通知 1 条；无 reconciler 保持排队=True，notifier 停止期间通知 0 条，未重跑=True | 一致 | `main.json` / `lite.json` → cases["CTL-01"]；比较 156 项，差异 0 项，遮挡相关排除 6 项 |
| RES-01 收尾：资源回收与无残留（cross/normal） | 本轮仍活跃 0，Redis {'active': 0, 'outstanding': 0}，意外重启 {'api': 0, 'reconciler': 0, 'notifier': 0, 'file-worker': 0, 'stream-worker': 0, 'mediamtx': 0, 'cuda-mps': 0} | 本轮仍活跃 0，Redis {'active': 0, 'outstanding': 0}，意外重启 {'api': 0, 'reconciler': 0, 'notifier': 0, 'file-worker': 0, 'stream-worker': 0, 'mediamtx': 0, 'cuda-mps': 0} | 一致 | `main.json` / `lite.json` → cases["RES-01"]；比较 18 项，差异 0 项，遮挡相关排除 0 项 |

## 3. 差异与执行问题明细

### DEP-01 部署事实与运行时后端证明：不一致


| 字段 | main | lite |
|---|---|---|
| worker_env.file-worker.GPU_OUTPUT_THREAD | None | true |
| worker_env.stream-worker.GPU_OUTPUT_THREAD | None | true |

### FILE-11 排队中取消（图片与视频）：不一致


| 字段 | main | lite |
|---|---|---|
| queued_image.record.dispatch_pending | False | True |
| queued_video.record.dispatch_pending | False | True |

### VID-04 URL 提交（mosaic）与调度头组合：不一致


| 字段 | main | lite |
|---|---|---|
| url_mosaic.trace.time.dispatch_s | 3.39 | 13.01 |

main 自身波动（不计入不一致）：

| 字段 | main | lite | main 对照轮 |
|---|---|---|---|
| interval3_template.trace.time.dispatch_s | 30.08 | 2.45 | 2.46 |

### VID-06 3 个视频 2 个 file-worker 并发调度：不一致


| 字段 | main | lite |
|---|---|---|
| video0.trace.time.dispatch_s | 5.32 | 25.57 |

main 自身波动（不计入不一致）：

| 字段 | main | lite | main 对照轮 |
|---|---|---|---|
| video2.trace.time.dispatch_s | 31.76 | 4.57 | 2.47 |

### VID-08 不支持的容器、轨道和超限：不一致


| 字段 | main | lite |
|---|---|---|
| mp2-audio.mp4.trace.time.dispatch_s | 1.91 | 45.96 |
| wide.mp4.trace.time.dispatch_s | 19.9 | 3.43 |

### STR-01 默认建流→running→拉流播放→停止：一致（差异属 main 自身波动）


main 自身波动（不计入不一致）：

| 字段 | main | lite | main 对照轮 |
|---|---|---|---|
| lifecycle.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] |
| lifecycle.stop.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] |
| running.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] |
| stop_again.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] |

### STR-03 源不可达：退避重试与 recovering 中停止：不一致


| 字段 | main | lite |
|---|---|---|
| time.retry_intervals_s | [1.0] | [1.0, 14.3] |

### STR-04 运行中断源、源卡住后恢复：不一致


| 字段 | main | lite |
|---|---|---|
| lifecycle.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'unanchored_audio_packets'] |
| lifecycle.stop.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'unanchored_audio_packets'] |

### STR-05 外部推流地址不可达：不一致


| 字段 | main | lite |
|---|---|---|
| unreachable_publish.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'unanchored_audio_packets'] |
| unreachable_publish.stop.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'unanchored_audio_packets'] |

### STR-07 stream-worker 优雅重启与强杀：接管、无 worker 停止、不复活：不一致


| 字段 | main | lite |
|---|---|---|
| fresh.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'unanchored_audio_packets'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] |
| killed_task.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] |
| stop_without_worker.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] |

### STR-08 MediaMTX 重启后默认输出恢复：不一致


| 字段 | main | lite |
|---|---|---|
| lifecycle.final.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] |
| lifecycle.stop.task.stats_fields | ['dropped_frames', 'elapsed_seconds', 'processed_frames'] | ['dropped_frames', 'elapsed_seconds', 'processed_frames', 'recovered_audio_packets', 'unanchored_audio_packets'] |

### STR-09 长稳（可选，--long-seconds>0 时执行）：未执行

- main 未执行：未设置 --long-seconds
- lite 未执行：未设置 --long-seconds

## 4. 按含义比较与排除的字段

- 任务 id：按在观测中出现的顺序编号为 `<idN>` 后比较；时间戳 `YYYY-MM-DD HH:MM:SS` 只校验格式（替换为 `<ts>`），另以 timestamps_ordered 校验 created_at ≤ updated_at；幂等键本轮前缀统一为 `compat-<run>`。
- time.* 业务时序：|main−lite| ≤ max(5 秒, 50%) 视为一致，列表逐项比较且长度须相同。
- info.*：耗时、实时流帧计数、状态轨迹、显存、竞态结果分布，只列出两边实测值，不判定。
- mask.*（遮挡相关，明确排除）：结果文件字节数与 sha256、解码像素摘要、无目标图输出是否等于输入；两边取值逐项列出如下。

**IMG-01**

| 字段 | main | lite |
|---|---|---|
| first.result.mask.bytes | 114532 | 111691 |
| first.result.mask.pixels_equal_input | False | False |
| first.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| first.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |
| repeat.result.mask.bytes | 114532 | 111691 |
| repeat.result.mask.pixels_equal_input | False | False |
| repeat.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| repeat.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |

**IMG-02**

| 字段 | main | lite |
|---|---|---|
| plain.result.mask.bytes | 781 | 781 |
| plain.result.mask.pixels_equal_input | True | True |
| plain.result.mask.pixels_sha256 | 867a038356e1b7de18e6b8889e996aad58e95d9cba9b8bd97928385a81075dd2 | 867a038356e1b7de18e6b8889e996aad58e95d9cba9b8bd97928385a81075dd2 |
| plain.result.mask.sha256 | ca9f82184c5331a3fd7a9ff8392afbbd4165d59482929ecdd8f7e8156f10c8b7 | ca9f82184c5331a3fd7a9ff8392afbbd4165d59482929ecdd8f7e8156f10c8b7 |

**IMG-03**

| 字段 | main | lite |
|---|---|---|
| url_plain_png.result.mask.bytes | 781 | 781 |
| url_plain_png.result.mask.pixels_equal_input | True | True |
| url_plain_png.result.mask.pixels_sha256 | 867a038356e1b7de18e6b8889e996aad58e95d9cba9b8bd97928385a81075dd2 | 867a038356e1b7de18e6b8889e996aad58e95d9cba9b8bd97928385a81075dd2 |
| url_plain_png.result.mask.sha256 | ca9f82184c5331a3fd7a9ff8392afbbd4165d59482929ecdd8f7e8156f10c8b7 | ca9f82184c5331a3fd7a9ff8392afbbd4165d59482929ecdd8f7e8156f10c8b7 |
| url_plate_mosaic.result.mask.bytes | 24547 | 24192 |
| url_plate_mosaic.result.mask.pixels_equal_input | False | False |
| url_plate_mosaic.result.mask.pixels_sha256 | f0c1ed662839130d89aa9df113e59b931eda58a3d2444b2725ac4b1ffdd75fa4 | ba7e3c423c83376adb68d068b99b962b4e01e21eeab0c5f4e654c673a6dadd58 |
| url_plate_mosaic.result.mask.sha256 | b385eca79096d9481c1fd1077dd622d0932e08a5a8cc1e25278df540d80678fc | 56be3c6aa4fced7b66bab4ccb2057c2737e7de18128ebd46e6edda0b18866329 |

**IMG-04**

| 字段 | main | lite |
|---|---|---|
| cmyk.jpg.result.mask.bytes | 24923 | 25068 |
| cmyk.jpg.result.mask.pixels_equal_input | False | False |
| cmyk.jpg.result.mask.pixels_sha256 | da2080085571818a5440ef03ba1979dccecee6854c8495e3caf718e4db6cd17a | 35bf97b7289a5b1fcab7a3b52d66e79feedf340e943449ac0317179f99cbb2ff |
| cmyk.jpg.result.mask.sha256 | d5ddbcc1911b9238b4671d45e64dbf8936bbbc9f9a6850b5672e8b14c4b8b0a2 | 09c71e8970fe967f2cea9663c03c90ce8e84afeb81547d3eaea8cd6f9247af11 |
| exif6.jpg.result.mask.bytes | 25950 | 25950 |
| exif6.jpg.result.mask.pixels_equal_input | False | False |
| exif6.jpg.result.mask.pixels_sha256 | 894b2132409935fac880039dccc60f7dd13c87a97aec515108c48e79def05ddc | 894b2132409935fac880039dccc60f7dd13c87a97aec515108c48e79def05ddc |
| exif6.jpg.result.mask.sha256 | 0f681dbb1991e78f7fe0ddd8253ab6c14c9a3af5f8690ac7bb887f1f66e257d7 | 0f681dbb1991e78f7fe0ddd8253ab6c14c9a3af5f8690ac7bb887f1f66e257d7 |
| gray.png.result.mask.bytes | 122857 | 130274 |
| gray.png.result.mask.pixels_equal_input | False | False |
| gray.png.result.mask.pixels_sha256 | dd6e67fd5180b78ef3e42609b833fe13af6bc3fd0a40634a191d0e956d807930 | 372d97beba06ea381565ad8862f7a198e00709d9e24eeee67910c3271f91530c |
| gray.png.result.mask.sha256 | da972994ed1d6e3db342e54d14084cd50df2ed4bbfda1fbb687b90135c46fb1b | 9110e916ac3ad42b06614dc7ca7eb25732dc050da76b296dc7c9390bb13811e3 |
| narrow.png.result.mask.bytes | 661 | 661 |
| narrow.png.result.mask.pixels_equal_input | True | True |
| narrow.png.result.mask.pixels_sha256 | 5ce627adb35d3599668328f355612f414c7baff2cece19f7a84fd05e11e3939b | 5ce627adb35d3599668328f355612f414c7baff2cece19f7a84fd05e11e3939b |
| narrow.png.result.mask.sha256 | c3a42e06395a1c05821062fa76b22f980ebfbaea0839ffd770732b1f6ee4ad5a | c3a42e06395a1c05821062fa76b22f980ebfbaea0839ffd770732b1f6ee4ad5a |
| palette.png.result.mask.bytes | 160262 | 151008 |
| palette.png.result.mask.pixels_equal_input | True | False |
| palette.png.result.mask.pixels_sha256 | bf6efbb81bd0aaf7fc8fbad535a11b0beb6c1487f414529f0970c1feb2585b17 | 6de3e3e928c5bf7780816beaa01ffbd110f838e7d7df00e5f7bf652f589a3bdd |
| palette.png.result.mask.sha256 | bdab60bc8312f57d735b4db606b12e07723d4e1a38bc75d122ac5993bbce31d9 | 9f8f899ccd7fb0366fefb92e7f89d753341e3d126c930a7e7038c3b904a9e18c |
| progressive.jpg.result.mask.bytes | 23589 | 24081 |
| progressive.jpg.result.mask.pixels_equal_input | False | False |
| progressive.jpg.result.mask.pixels_sha256 | cd9c80a4e6fb42d75e733bd974597a4f885b6e2b3795b79fd6ef7b0e3f95f44c | 98cd0f8f796ae4e715804d7f2bada54ee5790c60e774a0485b9c09decccce8e9 |
| progressive.jpg.result.mask.sha256 | d0cff05908a7c59849c62d433d8ed19db957df97aed39c6aed88e17b84d64b19 | 58406e168a2803cd73d80ef8f189ca9d72fda0e81901d7b25831bab26e2c41c5 |
| rgba.png.result.mask.bytes | 262641 | 271258 |
| rgba.png.result.mask.pixels_equal_input | False | False |
| rgba.png.result.mask.pixels_sha256 | da5d4a6e52f5e1fe44157c623b69b7b3ac75341a67c54f919a15baf371b046d2 | 140ce9a45b44df9611fa924d969a9f1da532a5ce94efcf6813c3ce3fb08ac76a |
| rgba.png.result.mask.sha256 | 019788390d599dadbf20b817a87e29907f6d5ac66813ea45bd2553142e67e200 | 38129d3759b370194ec48967b1698b8e036c1c982d95d1fd9be533a0fb07e747 |
| tiny.png.result.mask.bytes | 69 | 69 |
| tiny.png.result.mask.pixels_equal_input | True | True |
| tiny.png.result.mask.pixels_sha256 | 6951bbd9c2178b2a9d01714687307afda1eb6161ff8c398486a76683e7b42925 | 6951bbd9c2178b2a9d01714687307afda1eb6161ff8c398486a76683e7b42925 |
| tiny.png.result.mask.sha256 | 38cde640a8c23c5b3df30608d15afeb0d1680c1100eef2b86f6f9c0c689829f3 | 38cde640a8c23c5b3df30608d15afeb0d1680c1100eef2b86f6f9c0c689829f3 |

**IMG-05**

| 字段 | main | lite |
|---|---|---|
| px40m.png.result.mask.bytes | 126612 | 126612 |
| px40m.png.result.mask.pixels_equal_input | True | True |
| px40m.png.result.mask.pixels_sha256 | d19352f75a3f1bd54b62a6e3869a93ec714f2daa8f4221df96bb70bb7ebd9cf9 | d19352f75a3f1bd54b62a6e3869a93ec714f2daa8f4221df96bb70bb7ebd9cf9 |
| px40m.png.result.mask.sha256 | 81c3ab4707be95b1468a9b3d45c3db17fdc5cd9f7c966c4bd301921afe9f2ed5 | 81c3ab4707be95b1468a9b3d45c3db17fdc5cd9f7c966c4bd301921afe9f2ed5 |

**IMG-06**

| 字段 | main | lite |
|---|---|---|
| original.result.mask.bytes | 114532 | 111691 |
| original.result.mask.pixels_equal_input | False | False |
| original.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| original.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |

**IMG-08**

| 字段 | main | lite |
|---|---|---|
| good_after1.result.mask.bytes | 114532 | 111691 |
| good_after1.result.mask.pixels_equal_input | False | False |
| good_after1.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| good_after1.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |
| good_after2.result.mask.bytes | 114532 | 111691 |
| good_after2.result.mask.pixels_equal_input | False | False |
| good_after2.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| good_after2.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |

**FILE-14**

| 字段 | main | lite |
|---|---|---|
| after_restart.result.mask.bytes | 114532 | 111691 |
| after_restart.result.mask.pixels_equal_input | False | False |
| after_restart.result.mask.pixels_sha256 | 3f5192259d22d78eb4879915d4dd39c6d03db0ee08fe6a6c632083102a0f918f | 1f120e0fcc51e3bf59e02c400667503ca46d21feaf7ed666498eddb8cb1d75cf |
| after_restart.result.mask.sha256 | d003b7acfe01ff4dd9b244b9e0cfa315da831d9e7c8ff6e7347bd235d2ce7cec | 4b94211d1496afda766decc34b75a00ee12499552a1e45d718714bd52eab0bb0 |

**FILE-15**

| 字段 | main | lite |
|---|---|---|
| after_restart.result.mask.bytes | 140 | 140 |
| after_restart.result.mask.pixels_equal_input | True | True |
| after_restart.result.mask.pixels_sha256 | c0d983fc1036d310660e261cfeeb3bb2205609d203ab7ea10145983575b79338 | c0d983fc1036d310660e261cfeeb3bb2205609d203ab7ea10145983575b79338 |
| after_restart.result.mask.sha256 | 12f8399aa6d9946fb7f6aa156a07743f7d137a227e69d40ae7e2d4ca1bba7240 | 12f8399aa6d9946fb7f6aa156a07743f7d137a227e69d40ae7e2d4ca1bba7240 |

**VID-01**

| 字段 | main | lite |
|---|---|---|
| video.result.mask.bytes | 5897942 | 5909967 |
| video.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |

**VID-02**

| 字段 | main | lite |
|---|---|---|
| audio.result.mask.bytes | 6225954 | 6237979 |
| audio.result.mask.sha256 | e8797351f2f0556ccaf57e04e7bd184426f94b5d52b658d9b302a4a21e836ba4 | b91881fe1674c213a5afc4e81c6801d61a765c4c93da49a32bd4376ee562b9b9 |

**VID-03**

| 字段 | main | lite |
|---|---|---|
| vfr.result.mask.bytes | 5897844 | 5904270 |
| vfr.result.mask.sha256 | f94138be3d9578f0da8bea91d1383569215417ee9a96bca94790f2f8355d2323 | 7711a02ffb81b3d40e3b8e2b6d70fb3e38b42fa024c1f63b694dd3d57e01d24d |

**VID-04**

| 字段 | main | lite |
|---|---|---|
| interval3_flow.result.mask.bytes | 5891169 | 5887588 |
| interval3_flow.result.mask.sha256 | 2d28e25ee055959b207ea2fc5666a87d64601dc78c0c49c15e286384a61dce09 | 5baa66d3f08f4d9d958a5119f2419a0c7376d8d1e2cda68b48eb6c696d31ed5a |
| interval3_template.result.mask.bytes | 5909361 | 5890125 |
| interval3_template.result.mask.sha256 | d969f4e1d0846e59daeea72a652332f7a11cccdb39ebaef9f1a3abd5ebb15982 | 9cc468f92423573f193125149ba600c56d461f72a3af86ca919d71942784d370 |
| url_mosaic.result.mask.bytes | 5887221 | 5900580 |
| url_mosaic.result.mask.sha256 | 1868ae8b293eb60a0875cb8e8a51875d5efb8b279380f2b2475990896b6d6c14 | 48753a32b761d10dc656ef63889e08b80a5c1e54ddba559c5fff3e37c68bd44d |

**VID-05**

| 字段 | main | lite |
|---|---|---|
| res1280.mp4.result.mask.bytes | 1772576 | 1772472 |
| res1280.mp4.result.mask.sha256 | 3b5611284c1d4528f011a9864d5bd57ad0dd899ba4aacb7396e22754a26c104e | 75f950496992ffe4d2dea40cce37793dcb821220ca4ad5cd53681a93b7940874 |
| res640.mp4.result.mask.bytes | 413821 | 413821 |
| res640.mp4.result.mask.sha256 | 8c0350eb0277bc77c79f64549adfeaebce49d9362f1900117b05cc59b544435d | 8c0350eb0277bc77c79f64549adfeaebce49d9362f1900117b05cc59b544435d |
| video.mp4.result.mask.bytes | 5897942 | 5909967 |
| video.mp4.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |
| yuv444.mp4.result.mask.bytes | 1805937 | 1804621 |
| yuv444.mp4.result.mask.sha256 | c2f3c6102a41dc8dd7258418377de5a90f20051a4d1fc798eaea84860b2fa218 | 4cc3b265fa6272f356d25407fa004a26191689dcead403f19adf8ec6854229fe |

**VID-06**

| 字段 | main | lite |
|---|---|---|
| video0.result.mask.bytes | 5897942 | 5909967 |
| video0.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |
| video1.result.mask.bytes | 5897942 | 5909967 |
| video1.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |
| video2.result.mask.bytes | 5897942 | 5909967 |
| video2.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |

**VID-07**

| 字段 | main | lite |
|---|---|---|
| good_after_corrupt.result.mask.bytes | 5897942 | 5909967 |
| good_after_corrupt.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |
| good_after_kill.result.mask.bytes | 5897942 | 5909967 |
| good_after_kill.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |

**VID-09**

| 字段 | main | lite |
|---|---|---|
| after1.result.mask.bytes | 5897942 | 5909967 |
| after1.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |
| after2.result.mask.bytes | 5897942 | 5909967 |
| after2.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |

**CTL-01**

| 字段 | main | lite |
|---|---|---|
| dispatch_after_reconciler.result.mask.bytes | 140 | 140 |
| dispatch_after_reconciler.result.mask.pixels_equal_input | True | True |
| dispatch_after_reconciler.result.mask.pixels_sha256 | c0d983fc1036d310660e261cfeeb3bb2205609d203ab7ea10145983575b79338 | c0d983fc1036d310660e261cfeeb3bb2205609d203ab7ea10145983575b79338 |
| dispatch_after_reconciler.result.mask.sha256 | 12f8399aa6d9946fb7f6aa156a07743f7d137a227e69d40ae7e2d4ca1bba7240 | 12f8399aa6d9946fb7f6aa156a07743f7d137a227e69d40ae7e2d4ca1bba7240 |
| video_across_api_restart.result.mask.bytes | 5897942 | 5909967 |
| video_across_api_restart.result.mask.sha256 | 8ee8d7b575c187fe018425b3b55ad07935e0be29b59efd6df71e43f290eccd15 | 8e95e81130a42ee56e978be88f5254039935ccbfe47a9aa258bae33289dd8fee |

### 4.1 信息字段（不判定）

<details><summary>DEP-01（4 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.preflight.file-worker | quality_yolo | lite |
| info.preflight.stream-worker | quality_yolo | lite |
| info.worker_backend.file-worker | quality_yolo | lite |
| info.worker_backend.stream-worker | quality_yolo | lite |

</details>

<details><summary>IMG-01（11 项）</summary>

| 字段 | main | lite |
|---|---|---|
| first.create.task.info.dropped_frames | 0 | 0 |
| first.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| first.create.task.info.processed_frames | 0 | 0 |
| first.final.info.elapsed_seconds | 0.71981394290924 | 0.75815139804035 |
| first.trace.info.trace | [[72.59, 'queued', 'run', False, 1, None, 0], [72.85, 'processing', 'run', False, 2, None, 0], [73.37, 'processing', 'run', False, 2, None, 1], [73.63, 'succeeded', 'run', True, 3, None, 1]] | [[79.41, 'queued', 'run', False, 1, None, 0], [80.45, 'processing', 'run', False, 2, None, 0], [81.23, 'succeeded', 'run', True, 3, None, 1]] |
| repeat.create.task.info.dropped_frames | 0 | 0 |
| repeat.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| repeat.create.task.info.processed_frames | 0 | 0 |
| repeat.final.info.elapsed_seconds | 0.96613204292953 | 0.760418985039 |
| repeat.trace.info.trace | [[76.01, 'queued', 'run', False, 1, None, 0], [77.83, 'processing', 'run', False, 2, None, 0], [78.86, 'succeeded', 'run', True, 3, None, 1]] | [[83.58, 'queued', 'run', False, 1, None, 0], [85.41, 'processing', 'run', False, 2, None, 0], [86.19, 'succeeded', 'run', True, 3, None, 1]] |
| replay_after_terminal.view.task.info.elapsed_seconds | 0.71981394290924 | 0.75815139804035 |

</details>

<details><summary>IMG-02（5 项）</summary>

| 字段 | main | lite |
|---|---|---|
| plain.create.task.info.dropped_frames | 0 | 0 |
| plain.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| plain.create.task.info.processed_frames | 0 | 0 |
| plain.final.info.elapsed_seconds | 0.53110560006462 | 0.66954613290727 |
| plain.trace.info.trace | [[82.03, 'queued', 'run', False, 1, None, 0], [82.81, 'processing', 'run', False, 2, None, 0], [83.33, 'succeeded', 'run', True, 3, None, 1]] | [[89.35, 'queued', 'run', False, 1, None, 0], [90.39, 'processing', 'run', False, 2, None, 0], [91.18, 'succeeded', 'run', True, 3, None, 1]] |

</details>

<details><summary>IMG-03（10 项）</summary>

| 字段 | main | lite |
|---|---|---|
| url_plain_png.create.task.info.dropped_frames | 0 | 0 |
| url_plain_png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| url_plain_png.create.task.info.processed_frames | 0 | 0 |
| url_plain_png.final.info.elapsed_seconds | 0.56799563299865 | 0.80930412607267 |
| url_plain_png.trace.info.trace | [[83.43, 'queued', 'run', False, 1, None, 0], [87.85, 'processing', 'run', False, 2, None, 0], [88.63, 'succeeded', 'run', True, 3, None, 1]] | [[91.27, 'queued', 'run', False, 1, None, 0], [95.45, 'processing', 'run', False, 2, None, 0], [96.49, 'succeeded', 'run', True, 3, None, 1]] |
| url_plate_mosaic.create.task.info.dropped_frames | 0 | 0 |
| url_plate_mosaic.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| url_plate_mosaic.create.task.info.processed_frames | 0 | 0 |
| url_plate_mosaic.final.info.elapsed_seconds | 0.52058066916652 | 1.355639053043 |
| url_plate_mosaic.trace.info.trace | [[83.43, 'queued', 'run', False, 1, None, 0], [87.85, 'processing', 'run', False, 2, None, 0], [88.63, 'succeeded', 'run', True, 3, None, 1]] | [[91.27, 'queued', 'run', False, 1, None, 0], [95.45, 'processing', 'run', False, 2, None, 0], [97.01, 'succeeded', 'run', True, 3, None, 1]] |

</details>

<details><summary>IMG-04（40 项）</summary>

| 字段 | main | lite |
|---|---|---|
| cmyk.jpg.create.task.info.dropped_frames | 0 | 0 |
| cmyk.jpg.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| cmyk.jpg.create.task.info.processed_frames | 0 | 0 |
| cmyk.jpg.final.info.elapsed_seconds | 0.060500866966322 | 0.140059994068 |
| cmyk.jpg.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [94.05, 'processing', 'run', False, 2, None, 0], [94.31, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [101.99, 'processing', 'run', False, 2, None, 0], [102.25, 'succeeded', 'run', True, 3, None, 1]] |
| exif6.jpg.create.task.info.dropped_frames | 0 | 0 |
| exif6.jpg.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| exif6.jpg.create.task.info.processed_frames | 0 | 0 |
| exif6.jpg.final.info.elapsed_seconds | 0.53880013991147 | 0.59186722803861 |
| exif6.jpg.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [92.75, 'processing', 'run', False, 2, None, 0], [93.27, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [101.99, 'processing', 'run', False, 2, None, 0], [102.51, 'succeeded', 'run', True, 3, None, 1]] |
| gray.png.create.task.info.dropped_frames | 0 | 0 |
| gray.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| gray.png.create.task.info.processed_frames | 0 | 0 |
| gray.png.final.info.elapsed_seconds | 0.16327738412656 | 1.5347133078612 |
| gray.png.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [92.75, 'processing', 'run', False, 2, None, 0], [93.01, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [100.42, 'processing', 'run', False, 2, None, 0], [101.99, 'succeeded', 'run', True, 3, None, 1]] |
| narrow.png.create.task.info.dropped_frames | 0 | 0 |
| narrow.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| narrow.png.create.task.info.processed_frames | 0 | 0 |
| narrow.png.final.info.elapsed_seconds | 0.75907303905115 | 0.56226091692224 |
| narrow.png.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [94.05, 'processing', 'run', False, 2, None, 0], [94.83, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [100.42, 'processing', 'run', False, 2, None, 0], [100.94, 'succeeded', 'run', True, 3, None, 1]] |
| palette.png.create.task.info.dropped_frames | 0 | 0 |
| palette.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| palette.png.create.task.info.processed_frames | 0 | 0 |
| palette.png.final.info.elapsed_seconds | 0.21655991696753 | 0.19739789492451 |
| palette.png.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [94.05, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [101.73, 'processing', 'run', False, 2, None, 0], [101.99, 'succeeded', 'run', True, 3, None, 1]] |
| progressive.jpg.create.task.info.dropped_frames | 0 | 0 |
| progressive.jpg.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| progressive.jpg.create.task.info.processed_frames | 0 | 0 |
| progressive.jpg.final.info.elapsed_seconds | 0.068819607142359 | 0.085878952173516 |
| progressive.jpg.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [94.31, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [100.94, 'processing', 'run', False, 2, None, 0], [101.21, 'succeeded', 'run', True, 3, None, 1]] |
| rgba.png.create.task.info.dropped_frames | 0 | 0 |
| rgba.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| rgba.png.create.task.info.processed_frames | 0 | 0 |
| rgba.png.final.info.elapsed_seconds | 0.74105502199382 | 0.23172000097111 |
| rgba.png.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [93.53, 'processing', 'run', False, 2, None, 0], [94.05, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [102.25, 'processing', 'run', False, 2, None, 0], [102.51, 'succeeded', 'run', True, 3, None, 1]] |
| tiny.png.create.task.info.dropped_frames | 0 | 0 |
| tiny.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| tiny.png.create.task.info.processed_frames | 0 | 0 |
| tiny.png.final.info.elapsed_seconds | 0.8838026879821 | 0.48781448206864 |
| tiny.png.trace.info.trace | [[90.92, 'queued', 'run', False, 1, None, 0], [93.01, 'processing', 'run', False, 2, None, 0], [94.05, 'succeeded', 'run', True, 3, None, 1]] | [[99.37, 'queued', 'run', False, 1, None, 0], [101.21, 'processing', 'run', False, 2, None, 0], [101.73, 'succeeded', 'run', True, 3, None, 1]] |

</details>

<details><summary>IMG-05（12 项）</summary>

| 字段 | main | lite |
|---|---|---|
| px40m-over.png.create.task.info.dropped_frames | 0 | 0 |
| px40m-over.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| px40m-over.png.create.task.info.processed_frames | 0 | 0 |
| px40m-over.png.final.info.dropped_frames | 0 | 0 |
| px40m-over.png.final.info.elapsed_seconds | 0.0 | 0.0 |
| px40m-over.png.final.info.processed_frames | 0 | 0 |
| px40m-over.png.trace.info.trace | [[95.2, 'queued', 'run', False, 1, None, 0], [97.8, 'processing', 'run', False, 2, None, 0], [98.33, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[102.89, 'queued', 'run', False, 1, None, 0], [105.49, 'processing', 'run', False, 2, None, 0], [106.01, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| px40m.png.create.task.info.dropped_frames | 0 | 0 |
| px40m.png.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| px40m.png.create.task.info.processed_frames | 0 | 0 |
| px40m.png.final.info.elapsed_seconds | 2.5830361410044 | 2.6047866130248 |
| px40m.png.trace.info.trace | [[95.2, 'queued', 'run', False, 1, None, 0], [97.8, 'processing', 'run', False, 2, None, 0], [100.43, 'succeeded', 'run', True, 3, None, 1]] | [[102.89, 'queued', 'run', False, 1, None, 0], [105.49, 'processing', 'run', False, 2, None, 0], [108.1, 'succeeded', 'run', True, 3, None, 1]] |

</details>

<details><summary>IMG-06（15 项）</summary>

| 字段 | main | lite |
|---|---|---|
| original.create.task.info.dropped_frames | 0 | 0 |
| original.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| original.create.task.info.processed_frames | 0 | 0 |
| original.final.info.elapsed_seconds | 0.75736956507899 | 0.9313863129355 |
| original.trace.info.trace | [[102.22, 'queued', 'run', False, 1, None, 0], [103.0, 'processing', 'run', False, 2, None, 0], [120.44, 'succeeded', 'run', True, 3, None, 1]] | [[109.95, 'queued', 'run', False, 1, None, 0], [110.46, 'processing', 'run', False, 2, None, 0], [132.38, 'succeeded', 'run', True, 3, None, 1]] |
| replay_inflight.view.task.info.dropped_frames | 0 | 0 |
| replay_inflight.view.task.info.elapsed_seconds | 0.0 | 0.0 |
| replay_inflight.view.task.info.processed_frames | 0 | 0 |
| replay_terminal.view.task.info.elapsed_seconds | 0.75736956507899 | 0.9313863129355 |
| same_key_without_target.view.task.info.dropped_frames | 0 | 0 |
| same_key_without_target.view.task.info.elapsed_seconds | 0.0 | 0.0 |
| same_key_without_target.view.task.info.processed_frames | 0 | 0 |
| video_replay.view.task.info.dropped_frames | 0 | 0 |
| video_replay.view.task.info.elapsed_seconds | 0.0 | 0.0 |
| video_replay.view.task.info.processed_frames | 0 | 0 |

</details>

<details><summary>IMG-07（2 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.max_processing | 2 | 2 |
| info.max_queued | 20 | 20 |

</details>

<details><summary>IMG-08（24 项）</summary>

| 字段 | main | lite |
|---|---|---|
| corrupt1.create.task.info.dropped_frames | 0 | 0 |
| corrupt1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| corrupt1.create.task.info.processed_frames | 0 | 0 |
| corrupt1.final.info.dropped_frames | 0 | 0 |
| corrupt1.final.info.elapsed_seconds | 0.0 | 0.0 |
| corrupt1.final.info.processed_frames | 0 | 0 |
| corrupt1.trace.info.trace | [[135.92, 'queued', 'run', False, 1, None, 0], [138.0, 'processing', 'run', False, 2, None, 0], [138.78, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[148.22, 'queued', 'run', False, 1, None, 0], [150.82, 'processing', 'run', False, 2, None, 0], [151.35, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| corrupt2.create.task.info.dropped_frames | 0 | 0 |
| corrupt2.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| corrupt2.create.task.info.processed_frames | 0 | 0 |
| corrupt2.final.info.dropped_frames | 0 | 0 |
| corrupt2.final.info.elapsed_seconds | 0.0 | 0.0 |
| corrupt2.final.info.processed_frames | 0 | 0 |
| corrupt2.trace.info.trace | [[135.92, 'queued', 'run', False, 1, None, 0], [138.0, 'processing', 'run', False, 2, None, 0], [138.78, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[148.22, 'queued', 'run', False, 1, None, 0], [150.82, 'processing', 'run', False, 2, None, 0], [151.09, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| good_after1.create.task.info.dropped_frames | 0 | 0 |
| good_after1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| good_after1.create.task.info.processed_frames | 0 | 0 |
| good_after1.final.info.elapsed_seconds | 0.68933194014244 | 0.71964582195505 |
| good_after1.trace.info.trace | [[141.11, 'queued', 'run', False, 1, None, 0], [143.19, 'processing', 'run', False, 2, None, 0], [160.65, 'succeeded', 'run', True, 3, None, 1]] | [[153.67, 'queued', 'run', False, 1, None, 0], [155.75, 'processing', 'run', False, 2, None, 0], [177.73, 'succeeded', 'run', True, 3, None, 1]] |
| good_after2.create.task.info.dropped_frames | 0 | 0 |
| good_after2.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| good_after2.create.task.info.processed_frames | 0 | 0 |
| good_after2.final.info.elapsed_seconds | 0.67155884113163 | 0.68396809697151 |
| good_after2.trace.info.trace | [[141.11, 'queued', 'run', False, 1, None, 0], [143.19, 'processing', 'run', False, 2, None, 0], [161.68, 'succeeded', 'run', True, 3, None, 1]] | [[153.67, 'queued', 'run', False, 1, None, 0], [155.75, 'processing', 'run', False, 2, None, 0], [176.96, 'succeeded', 'run', True, 3, None, 1]] |

</details>

<details><summary>IMG-09（28 项）</summary>

| 字段 | main | lite |
|---|---|---|
| image.bmp.create.task.info.dropped_frames | 0 | 0 |
| image.bmp.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| image.bmp.create.task.info.processed_frames | 0 | 0 |
| image.bmp.final.info.dropped_frames | 0 | 0 |
| image.bmp.final.info.elapsed_seconds | 0.0 | 0.0 |
| image.bmp.final.info.processed_frames | 0 | 0 |
| image.bmp.trace.info.trace | [[162.08, 'queued', 'run', False, 1, None, 0], [163.12, 'processing', 'run', False, 2, None, 0], [163.65, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[178.23, 'queued', 'run', False, 1, None, 0], [180.84, 'processing', 'run', False, 2, None, 0], [181.36, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| image.gif.create.task.info.dropped_frames | 0 | 0 |
| image.gif.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| image.gif.create.task.info.processed_frames | 0 | 0 |
| image.gif.final.info.dropped_frames | 0 | 0 |
| image.gif.final.info.elapsed_seconds | 0.0 | 0.0 |
| image.gif.final.info.processed_frames | 0 | 0 |
| image.gif.trace.info.trace | [[162.08, 'queued', 'run', False, 1, None, 0], [163.12, 'processing', 'run', False, 2, None, 0], [163.65, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[178.23, 'queued', 'run', False, 1, None, 0], [181.36, 'processing', 'run', False, 2, None, 0], [202.22, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| image.webp.create.task.info.dropped_frames | 0 | 0 |
| image.webp.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| image.webp.create.task.info.processed_frames | 0 | 0 |
| image.webp.final.info.dropped_frames | 0 | 0 |
| image.webp.final.info.elapsed_seconds | 0.0 | 0.0 |
| image.webp.final.info.processed_frames | 0 | 0 |
| image.webp.trace.info.trace | [[162.08, 'queued', 'run', False, 1, None, 0], [163.65, 'processing', 'run', False, 2, None, 0], [181.38, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[178.23, 'queued', 'run', False, 1, None, 0], [181.36, 'processing', 'run', False, 2, None, 0], [201.69, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| video.mp4.create.task.info.dropped_frames | 0 | 0 |
| video.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video.mp4.create.task.info.processed_frames | 0 | 0 |
| video.mp4.final.info.dropped_frames | 0 | 0 |
| video.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| video.mp4.final.info.processed_frames | 0 | 0 |
| video.mp4.trace.info.trace | [[162.08, 'queued', 'run', False, 1, None, 0], [163.65, 'processing', 'run', False, 2, None, 0], [181.64, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[178.23, 'queued', 'run', False, 1, None, 0], [180.84, 'processing', 'run', False, 2, None, 0], [181.36, 'failed', 'run', False, 3, 'processing_failed', 0]] |

</details>

<details><summary>FILE-10（28 项）</summary>

| 字段 | main | lite |
|---|---|---|
| image_404.create.task.info.dropped_frames | 0 | 0 |
| image_404.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| image_404.create.task.info.processed_frames | 0 | 0 |
| image_404.final.info.dropped_frames | 0 | 0 |
| image_404.final.info.elapsed_seconds | 0.0 | 0.0 |
| image_404.final.info.processed_frames | 0 | 0 |
| image_404.trace.info.trace | [[181.79, 'queued', 'run', False, 1, None, 0], [183.36, 'processing', 'run', False, 2, None, 0], [183.62, 'failed', 'run', False, 3, 'source_unreachable', 0]] | [[202.37, 'queued', 'run', False, 1, None, 0], [206.04, 'failed', 'run', False, 3, 'source_unreachable', 0]] |
| image_over_limit.create.task.info.dropped_frames | 0 | 0 |
| image_over_limit.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| image_over_limit.create.task.info.processed_frames | 0 | 0 |
| image_over_limit.final.info.dropped_frames | 0 | 0 |
| image_over_limit.final.info.elapsed_seconds | 0.0 | 0.0 |
| image_over_limit.final.info.processed_frames | 0 | 0 |
| image_over_limit.trace.info.trace | [[181.79, 'queued', 'run', False, 1, None, 0], [183.36, 'processing', 'run', False, 2, None, 0], [183.62, 'failed', 'run', False, 3, 'media_too_large', 0]] | [[202.37, 'queued', 'run', False, 1, None, 0], [206.04, 'processing', 'run', False, 2, None, 0], [206.3, 'failed', 'run', False, 3, 'media_too_large', 0]] |
| redirect_loopback.create.task.info.dropped_frames | 0 | 0 |
| redirect_loopback.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| redirect_loopback.create.task.info.processed_frames | 0 | 0 |
| redirect_loopback.final.info.dropped_frames | 0 | 0 |
| redirect_loopback.final.info.elapsed_seconds | 0.0 | 0.0 |
| redirect_loopback.final.info.processed_frames | 0 | 0 |
| redirect_loopback.trace.info.trace | [[181.79, 'queued', 'run', False, 1, None, 0], [183.36, 'failed', 'run', False, 3, 'source_not_allowed', 0]] | [[202.37, 'queued', 'run', False, 1, None, 0], [206.04, 'processing', 'run', False, 2, None, 0], [206.3, 'failed', 'run', False, 3, 'source_not_allowed', 0]] |
| video_404.create.task.info.dropped_frames | 0 | 0 |
| video_404.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video_404.create.task.info.processed_frames | 0 | 0 |
| video_404.final.info.dropped_frames | 0 | 0 |
| video_404.final.info.elapsed_seconds | 0.0 | 0.0 |
| video_404.final.info.processed_frames | 0 | 0 |
| video_404.trace.info.trace | [[181.79, 'queued', 'run', False, 1, None, 0], [183.36, 'failed', 'run', False, 3, 'source_unreachable', 0]] | [[202.37, 'queued', 'run', False, 1, None, 0], [206.04, 'failed', 'run', False, 3, 'source_unreachable', 0]] |

</details>

<details><summary>FILE-11（46 项）</summary>

| 字段 | main | lite |
|---|---|---|
| long0.cancel.task.info.dropped_frames | 0 | 0 |
| long0.cancel.task.info.elapsed_seconds | 7.6950733771082 | 7.2174024891574 |
| long0.cancel.task.info.processed_frames | 65 | 90 |
| long0.create.task.info.dropped_frames | 0 | 0 |
| long0.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| long0.create.task.info.processed_frames | 0 | 0 |
| long0.final.info.dropped_frames | 0 | 0 |
| long0.final.info.elapsed_seconds | 7.6950733771082 | 7.2174024891574 |
| long0.final.info.processed_frames | 65 | 90 |
| long0.trace.info.trace | [[187.73, 'queued', 'run', False, 1, None, 0], [188.25, 'processing', 'run', False, 2, None, 0], [207.06, 'processing', 'run', False, 2, None, 1], [213.1, 'processing', 'cancelled', False, 3, None, 65… | [[210.3, 'queued', 'run', False, 1, None, 0], [211.08, 'processing', 'run', False, 2, None, 0], [233.06, 'processing', 'run', False, 2, None, 2], [239.1, 'processing', 'cancelled', False, 3, None, 90]… |
| long1.cancel.task.info.dropped_frames | 0 | 0 |
| long1.cancel.task.info.elapsed_seconds | 10.775421828963 | 11.564848039998 |
| long1.cancel.task.info.processed_frames | 99 | 174 |
| long1.create.task.info.dropped_frames | 0 | 0 |
| long1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| long1.create.task.info.processed_frames | 0 | 0 |
| long1.final.info.dropped_frames | 0 | 0 |
| long1.final.info.elapsed_seconds | 10.775421828963 | 11.564848039998 |
| long1.final.info.processed_frames | 99 | 174 |
| long1.trace.info.trace | [[187.73, 'queued', 'run', False, 1, None, 0], [188.25, 'processing', 'run', False, 2, None, 0], [207.58, 'processing', 'run', False, 2, None, 2], [216.44, 'processing', 'cancelled', False, 3, None, 9… | [[210.3, 'queued', 'run', False, 1, None, 0], [211.08, 'processing', 'run', False, 2, None, 0], [233.32, 'processing', 'run', False, 2, None, 4], [243.45, 'processing', 'cancelled', False, 3, None, 17… |
| queued_image.cancel.task.info.dropped_frames | 0 | 0 |
| queued_image.cancel.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_image.cancel.task.info.processed_frames | 0 | 0 |
| queued_image.cancel_again.task.info.dropped_frames | 0 | 0 |
| queued_image.cancel_again.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_image.cancel_again.task.info.processed_frames | 0 | 0 |
| queued_image.create.task.info.dropped_frames | 0 | 0 |
| queued_image.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_image.create.task.info.processed_frames | 0 | 0 |
| queued_image.final.info.dropped_frames | 0 | 0 |
| queued_image.final.info.elapsed_seconds | 0.0 | 0.0 |
| queued_image.final.info.processed_frames | 0 | 0 |
| queued_image.trace.info.trace | [[208.8, 'cancelled', 'cancelled', False, 2, None, 0]] | [[234.55, 'cancelled', 'cancelled', False, 2, None, 0]] |
| queued_video.cancel.task.info.dropped_frames | 0 | 0 |
| queued_video.cancel.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_video.cancel.task.info.processed_frames | 0 | 0 |
| queued_video.cancel_again.task.info.dropped_frames | 0 | 0 |
| queued_video.cancel_again.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_video.cancel_again.task.info.processed_frames | 0 | 0 |
| queued_video.create.task.info.dropped_frames | 0 | 0 |
| queued_video.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| queued_video.create.task.info.processed_frames | 0 | 0 |
| queued_video.final.info.dropped_frames | 0 | 0 |
| queued_video.final.info.elapsed_seconds | 0.0 | 0.0 |
| queued_video.final.info.processed_frames | 0 | 0 |
| queued_video.trace.info.trace | [[208.8, 'cancelled', 'cancelled', False, 2, None, 0]] | [[234.55, 'cancelled', 'cancelled', False, 2, None, 0]] |

</details>

<details><summary>FILE-12（10 项）</summary>

| 字段 | main | lite |
|---|---|---|
| cancel.task.info.dropped_frames | 0 | 0 |
| cancel.task.info.elapsed_seconds | 0.0 | 0.0 |
| cancel.task.info.processed_frames | 0 | 0 |
| slow_download.create.task.info.dropped_frames | 0 | 0 |
| slow_download.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| slow_download.create.task.info.processed_frames | 0 | 0 |
| slow_download.final.info.dropped_frames | 0 | 0 |
| slow_download.final.info.elapsed_seconds | 0.0 | 0.0 |
| slow_download.final.info.processed_frames | 0 | 0 |
| slow_download.trace.info.trace | [[220.6, 'queued', 'run', False, 1, None, 0], [223.51, 'processing', 'run', False, 2, None, 0], [225.53, 'processing', 'cancelled', False, 3, None, 0], [226.57, 'cancelled', 'cancelled', False, 4, Non… | [[247.09, 'queued', 'run', False, 1, None, 0], [251.0, 'processing', 'run', False, 2, None, 0], [253.02, 'processing', 'cancelled', False, 3, None, 0], [253.28, 'cancelled', 'cancelled', False, 4, Non… |

</details>

<details><summary>FILE-13（1 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.outcomes | ['200->cancelled', '200->cancelled', '200->cancelled', '200->cancelled', '200->cancelled', '200->cancelled', '200->cancelled', '200->cancelled'] | ['200->cancelled', '200->cancelled', '202->cancelled', '200->cancelled', '200->cancelled', '200->cancelled', '202->cancelled', '200->cancelled'] |

</details>

<details><summary>FILE-14（13 项）</summary>

| 字段 | main | lite |
|---|---|---|
| after_restart.create.task.info.dropped_frames | 0 | 0 |
| after_restart.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| after_restart.create.task.info.processed_frames | 0 | 0 |
| after_restart.final.info.elapsed_seconds | 0.72671125899069 | 0.72679959307425 |
| after_restart.trace.info.trace | [[299.76, 'queued', 'run', False, 1, None, 0], [303.67, 'processing', 'run', False, 2, None, 0], [304.44, 'succeeded', 'run', True, 3, None, 1]] | [[344.38, 'queued', 'run', False, 1, None, 0], [346.46, 'processing', 'run', False, 2, None, 0], [346.98, 'succeeded', 'run', True, 3, None, 1]] |
| info.ready_after_start_s | 20.3 | 24.4 |
| killed.create.task.info.dropped_frames | 0 | 0 |
| killed.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| killed.create.task.info.processed_frames | 0 | 0 |
| killed.final.info.dropped_frames | 0 | 0 |
| killed.final.info.elapsed_seconds | 1.6873571712058 | 1.2719105179422 |
| killed.final.info.processed_frames | 3 | 4 |
| killed.trace.info.trace | [[232.93, 'queued', 'run', False, 1, None, 0], [233.45, 'processing', 'run', False, 2, None, 0], [252.74, 'processing', 'run', False, 2, None, 3], [273.64, 'failed', 'run', False, 3, 'worker_lost', 3]… | [[270.21, 'queued', 'run', False, 1, None, 0], [271.25, 'processing', 'run', False, 2, None, 0], [292.37, 'processing', 'run', False, 2, None, 4], [316.18, 'failed', 'run', False, 3, 'worker_lost', 4]… |

</details>

<details><summary>FILE-15（20 项）</summary>

| 字段 | main | lite |
|---|---|---|
| after_restart.create.task.info.dropped_frames | 0 | 0 |
| after_restart.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| after_restart.create.task.info.processed_frames | 0 | 0 |
| after_restart.final.info.elapsed_seconds | 0.72491583088413 | 0.71288237092085 |
| after_restart.trace.info.trace | [[343.19, 'queued', 'run', False, 1, None, 0], [343.71, 'processing', 'run', False, 2, None, 0], [344.49, 'succeeded', 'run', True, 3, None, 1]] | [[385.99, 'queued', 'run', False, 1, None, 0], [386.51, 'processing', 'run', False, 2, None, 0], [387.29, 'succeeded', 'run', True, 3, None, 1]] |
| download_inflight.create.task.info.dropped_frames | 0 | 0 |
| download_inflight.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| download_inflight.create.task.info.processed_frames | 0 | 0 |
| download_inflight.final.info.dropped_frames | 0 | 0 |
| download_inflight.final.info.elapsed_seconds | 0.0 | 0.0 |
| download_inflight.final.info.processed_frames | 0 | 0 |
| download_inflight.trace.info.trace | [[310.12, 'queued', 'run', False, 1, None, 0], [313.76, 'processing', 'run', False, 2, None, 0], [338.79, 'failed', 'run', False, 3, 'worker_lost', 0]] | [[352.36, 'queued', 'run', False, 1, None, 0], [356.52, 'processing', 'run', False, 2, None, 0], [381.58, 'failed', 'run', False, 3, 'worker_lost', 0]] |
| info.ready_after_restart_s | 0.1 | 0.1 |
| video_inflight.create.task.info.dropped_frames | 0 | 0 |
| video_inflight.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video_inflight.create.task.info.processed_frames | 0 | 0 |
| video_inflight.final.info.dropped_frames | 0 | 0 |
| video_inflight.final.info.elapsed_seconds | 6.038918127073 | 6.0635032739956 |
| video_inflight.final.info.processed_frames | 58 | 91 |
| video_inflight.trace.info.trace | [[305.4, 'queued', 'run', False, 1, None, 0], [308.52, 'processing', 'run', False, 2, None, 0], [310.09, 'processing', 'run', False, 2, None, 2], [317.71, 'processing', 'run', False, 2, None, 58], [33… | [[348.16, 'queued', 'run', False, 1, None, 0], [351.28, 'processing', 'run', False, 2, None, 0], [352.34, 'processing', 'run', False, 2, None, 3], [360.75, 'processing', 'run', False, 2, None, 91], [3… |

</details>

<details><summary>VID-01（5 项）</summary>

| 字段 | main | lite |
|---|---|---|
| video.create.task.info.dropped_frames | 0 | 0 |
| video.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video.create.task.info.processed_frames | 0 | 0 |
| video.final.info.elapsed_seconds | 30.764714927878 | 16.507101783063 |
| video.trace.info.trace | [[344.89, 'queued', 'run', False, 1, None, 0], [348.82, 'processing', 'run', False, 2, None, 0], [350.11, 'processing', 'run', False, 2, None, 3], [350.37, 'processing', 'run', False, 2, None, 5], [35… | [[387.68, 'queued', 'run', False, 1, None, 0], [391.59, 'processing', 'run', False, 2, None, 0], [392.89, 'processing', 'run', False, 2, None, 1], [393.15, 'processing', 'run', False, 2, None, 4], [39… |

</details>

<details><summary>VID-02（5 项）</summary>

| 字段 | main | lite |
|---|---|---|
| audio.create.task.info.dropped_frames | 0 | 0 |
| audio.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| audio.create.task.info.processed_frames | 0 | 0 |
| audio.final.info.elapsed_seconds | 28.330686237896 | 15.101943896851 |
| audio.trace.info.trace | [[382.54, 'queued', 'run', False, 1, None, 0], [383.84, 'processing', 'run', False, 2, None, 0], [385.66, 'processing', 'run', False, 2, None, 3], [385.92, 'processing', 'run', False, 2, None, 6], [38… | [[411.28, 'queued', 'run', False, 1, None, 0], [411.54, 'processing', 'run', False, 2, None, 0], [412.58, 'processing', 'run', False, 2, None, 1], [412.84, 'processing', 'run', False, 2, None, 4], [41… |

</details>

<details><summary>VID-03（5 项）</summary>

| 字段 | main | lite |
|---|---|---|
| vfr.create.task.info.dropped_frames | 0 | 0 |
| vfr.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| vfr.create.task.info.processed_frames | 0 | 0 |
| vfr.final.info.elapsed_seconds | 30.858354561031 | 11.546220707009 |
| vfr.trace.info.trace | [[413.09, 'queued', 'run', False, 1, None, 0], [413.88, 'processing', 'run', False, 2, None, 0], [414.67, 'processing', 'run', False, 2, None, 2], [414.93, 'processing', 'run', False, 2, None, 5], [41… | [[427.52, 'queued', 'run', False, 1, None, 0], [431.67, 'processing', 'run', False, 2, None, 0], [431.93, 'processing', 'run', False, 2, None, 3], [432.19, 'processing', 'run', False, 2, None, 10], [4… |

</details>

<details><summary>VID-04（15 项）</summary>

| 字段 | main | lite |
|---|---|---|
| interval3_flow.create.task.info.dropped_frames | 0 | 0 |
| interval3_flow.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| interval3_flow.create.task.info.processed_frames | 0 | 0 |
| interval3_flow.final.info.elapsed_seconds | 26.298169876914 | 12.44002988399 |
| interval3_flow.trace.info.trace | [[445.83, 'queued', 'run', False, 1, None, 0], [448.95, 'processing', 'run', False, 2, None, 0], [450.0, 'processing', 'run', False, 2, None, 1], [450.26, 'processing', 'run', False, 2, None, 4], [450… | [[444.3, 'queued', 'run', False, 1, None, 0], [446.64, 'processing', 'run', False, 2, None, 0], [447.68, 'processing', 'run', False, 2, None, 4], [447.94, 'processing', 'run', False, 2, None, 10], [44… |
| interval3_template.create.task.info.dropped_frames | 0 | 0 |
| interval3_template.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| interval3_template.create.task.info.processed_frames | 0 | 0 |
| interval3_template.final.info.elapsed_seconds | 12.216238662135 | 10.245237844996 |
| interval3_template.trace.info.trace | [[445.83, 'queued', 'run', False, 1, None, 0], [475.79, 'processing', 'run', False, 2, None, 0], [476.31, 'processing', 'run', False, 2, None, 5], [476.57, 'processing', 'run', False, 2, None, 9], [47… | [[444.3, 'queued', 'run', False, 1, None, 0], [446.64, 'processing', 'run', False, 2, None, 0], [447.68, 'processing', 'run', False, 2, None, 9], [447.94, 'processing', 'run', False, 2, None, 18], [44… |
| url_mosaic.create.task.info.dropped_frames | 0 | 0 |
| url_mosaic.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| url_mosaic.create.task.info.processed_frames | 0 | 0 |
| url_mosaic.final.info.elapsed_seconds | 27.581980802119 | 15.731074156007 |
| url_mosaic.trace.info.trace | [[445.83, 'queued', 'run', False, 1, None, 0], [448.95, 'processing', 'run', False, 2, None, 0], [449.74, 'processing', 'run', False, 2, None, 1], [450.0, 'processing', 'run', False, 2, None, 5], [450… | [[444.3, 'queued', 'run', False, 1, None, 0], [457.07, 'processing', 'run', False, 2, None, 0], [458.38, 'processing', 'run', False, 2, None, 2], [458.64, 'processing', 'run', False, 2, None, 7], [458… |

</details>

<details><summary>VID-05（20 项）</summary>

| 字段 | main | lite |
|---|---|---|
| res1280.mp4.create.task.info.dropped_frames | 0 | 0 |
| res1280.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| res1280.mp4.create.task.info.processed_frames | 0 | 0 |
| res1280.mp4.final.info.elapsed_seconds | 3.8309573130682 | 4.6794477021322 |
| res1280.mp4.trace.info.trace | [[492.99, 'queued', 'run', False, 1, None, 0], [494.29, 'processing', 'run', False, 2, None, 0], [495.07, 'processing', 'run', False, 2, None, 2], [495.33, 'processing', 'run', False, 2, None, 7], [49… | [[480.81, 'queued', 'run', False, 1, None, 0], [481.84, 'processing', 'run', False, 2, None, 0], [482.62, 'processing', 'run', False, 2, None, 4], [482.88, 'processing', 'run', False, 2, None, 8], [48… |
| res640.mp4.create.task.info.dropped_frames | 0 | 0 |
| res640.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| res640.mp4.create.task.info.processed_frames | 0 | 0 |
| res640.mp4.final.info.elapsed_seconds | 3.0140200611204 | 3.5575811751187 |
| res640.mp4.trace.info.trace | [[488.92, 'queued', 'run', False, 1, None, 0], [489.18, 'processing', 'run', False, 2, None, 0], [489.96, 'processing', 'run', False, 2, None, 6], [490.22, 'processing', 'run', False, 2, None, 13], [4… | [[474.66, 'queued', 'run', False, 1, None, 0], [476.74, 'processing', 'run', False, 2, None, 0], [477.51, 'processing', 'run', False, 2, None, 4], [477.78, 'processing', 'run', False, 2, None, 8], [47… |
| video.mp4.create.task.info.dropped_frames | 0 | 0 |
| video.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video.mp4.create.task.info.processed_frames | 0 | 0 |
| video.mp4.final.info.elapsed_seconds | 24.2989739771 | 14.341371826828 |
| video.mp4.trace.info.trace | [[503.09, 'queued', 'run', False, 1, None, 0], [504.13, 'processing', 'run', False, 2, None, 0], [504.65, 'processing', 'run', False, 2, None, 1], [504.91, 'processing', 'run', False, 2, None, 5], [50… | [[496.66, 'queued', 'run', False, 1, None, 0], [501.88, 'processing', 'run', False, 2, None, 0], [502.14, 'processing', 'run', False, 2, None, 1], [502.4, 'processing', 'run', False, 2, None, 6], [502… |
| yuv444.mp4.create.task.info.dropped_frames | 0 | 0 |
| yuv444.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| yuv444.mp4.create.task.info.processed_frames | 0 | 0 |
| yuv444.mp4.final.info.elapsed_seconds | 3.3132962351665 | 3.9411956849508 |
| yuv444.mp4.trace.info.trace | [[498.76, 'queued', 'run', False, 1, None, 0], [499.28, 'processing', 'run', False, 2, None, 0], [499.81, 'processing', 'run', False, 2, None, 5], [500.07, 'processing', 'run', False, 2, None, 10], [5… | [[487.1, 'queued', 'run', False, 1, None, 0], [491.78, 'processing', 'run', False, 2, None, 0], [492.3, 'processing', 'run', False, 2, None, 1], [492.56, 'processing', 'run', False, 2, None, 6], [492.… |

</details>

<details><summary>VID-06（16 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.max_processing | 2 | 2 |
| video0.create.task.info.dropped_frames | 0 | 0 |
| video0.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video0.create.task.info.processed_frames | 0 | 0 |
| video0.final.info.elapsed_seconds | 33.00564067089 | 14.259128270904 |
| video0.trace.info.trace | [[529.37, 'queued', 'run', False, 1, None, 0], [534.34, 'processing', 'run', False, 2, None, 0], [535.12, 'processing', 'run', False, 2, None, 3], [535.39, 'processing', 'run', False, 2, None, 6], [53… | [[517.31, 'queued', 'run', False, 1, None, 0], [542.43, 'processing', 'run', False, 2, None, 0], [542.69, 'processing', 'run', False, 2, None, 2], [542.95, 'processing', 'run', False, 2, None, 8], [54… |
| video1.create.task.info.dropped_frames | 0 | 0 |
| video1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video1.create.task.info.processed_frames | 0 | 0 |
| video1.final.info.elapsed_seconds | 26.422189461999 | 19.751501022838 |
| video1.trace.info.trace | [[529.37, 'queued', 'run', False, 1, None, 0], [534.34, 'processing', 'run', False, 2, None, 0], [534.86, 'processing', 'run', False, 2, None, 1], [535.12, 'processing', 'run', False, 2, None, 4], [53… | [[517.31, 'queued', 'run', False, 1, None, 0], [521.75, 'processing', 'run', False, 2, None, 0], [522.54, 'processing', 'run', False, 2, None, 4], [522.81, 'processing', 'run', False, 2, None, 9], [52… |
| video2.create.task.info.dropped_frames | 0 | 0 |
| video2.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video2.create.task.info.processed_frames | 0 | 0 |
| video2.final.info.elapsed_seconds | 24.723405641969 | 19.762992533157 |
| video2.trace.info.trace | [[529.37, 'queued', 'run', False, 1, None, 0], [561.01, 'processing', 'run', False, 2, None, 0], [561.53, 'processing', 'run', False, 2, None, 3], [561.79, 'processing', 'run', False, 2, None, 6], [56… | [[517.31, 'queued', 'run', False, 1, None, 0], [521.75, 'processing', 'run', False, 2, None, 0], [522.28, 'processing', 'run', False, 2, None, 2], [522.54, 'processing', 'run', False, 2, None, 6], [52… |

</details>

<details><summary>VID-07（31 项）</summary>

| 字段 | main | lite |
|---|---|---|
| child_killed_task.create.task.info.dropped_frames | 0 | 0 |
| child_killed_task.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| child_killed_task.create.task.info.processed_frames | 0 | 0 |
| child_killed_task.final.info.dropped_frames | 0 | 0 |
| child_killed_task.final.info.elapsed_seconds | 0.99389258795418 | 1.4921612069011 |
| child_killed_task.final.info.processed_frames | 8 | 4 |
| child_killed_task.trace.info.trace | [[639.36, 'queued', 'run', False, 1, None, 0], [639.62, 'processing', 'run', False, 2, None, 0], [640.14, 'processing', 'run', False, 2, None, 3], [640.57, 'processing', 'run', False, 2, None, 8], [64… | [[604.06, 'queued', 'run', False, 1, None, 0], [607.18, 'processing', 'run', False, 2, None, 0], [629.82, 'processing', 'run', False, 2, None, 1], [630.25, 'processing', 'run', False, 2, None, 4], [63… |
| garbage.create.task.info.dropped_frames | 0 | 0 |
| garbage.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| garbage.create.task.info.processed_frames | 0 | 0 |
| garbage.final.info.dropped_frames | 0 | 0 |
| garbage.final.info.elapsed_seconds | 0.0 | 0.0 |
| garbage.final.info.processed_frames | 0 | 0 |
| garbage.trace.info.trace | [[587.28, 'queued', 'run', False, 1, None, 0], [589.37, 'processing', 'run', False, 2, None, 0], [590.15, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[557.98, 'queued', 'run', False, 1, None, 0], [561.89, 'processing', 'run', False, 2, None, 0], [562.67, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| good_after_corrupt.create.task.info.dropped_frames | 0 | 0 |
| good_after_corrupt.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| good_after_corrupt.create.task.info.processed_frames | 0 | 0 |
| good_after_corrupt.final.info.elapsed_seconds | 26.456196611049 | 15.13148834114 |
| good_after_corrupt.trace.info.trace | [[592.55, 'queued', 'run', False, 1, None, 0], [594.63, 'processing', 'run', False, 2, None, 0], [613.05, 'processing', 'run', False, 2, None, 1], [613.31, 'processing', 'run', False, 2, None, 4], [61… | [[564.82, 'queued', 'run', False, 1, None, 0], [566.9, 'processing', 'run', False, 2, None, 0], [588.51, 'processing', 'run', False, 2, None, 3], [588.77, 'processing', 'run', False, 2, None, 4], [589… |
| good_after_kill.create.task.info.dropped_frames | 0 | 0 |
| good_after_kill.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| good_after_kill.create.task.info.processed_frames | 0 | 0 |
| good_after_kill.final.info.elapsed_seconds | 25.626015743939 | 16.121000804007 |
| good_after_kill.trace.info.trace | [[643.86, 'queued', 'run', False, 1, None, 0], [644.64, 'processing', 'run', False, 2, None, 0], [662.88, 'processing', 'run', False, 2, None, 4], [663.14, 'processing', 'run', False, 2, None, 7], [66… | [[633.26, 'queued', 'run', False, 1, None, 0], [637.21, 'processing', 'run', False, 2, None, 0], [657.74, 'processing', 'run', False, 2, None, 3], [658.0, 'processing', 'run', False, 2, None, 4], [658… |
| truncated.create.task.info.dropped_frames | 0 | 0 |
| truncated.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| truncated.create.task.info.processed_frames | 0 | 0 |
| truncated.final.info.dropped_frames | 0 | 0 |
| truncated.final.info.elapsed_seconds | 0.0 | 0.0 |
| truncated.final.info.processed_frames | 0 | 0 |
| truncated.trace.info.trace | [[587.28, 'queued', 'run', False, 1, None, 0], [589.37, 'processing', 'run', False, 2, None, 0], [590.15, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[557.98, 'queued', 'run', False, 1, None, 0], [561.89, 'processing', 'run', False, 2, None, 0], [562.41, 'failed', 'run', False, 3, 'processing_failed', 0]] |

</details>

<details><summary>VID-08（49 项）</summary>

| 字段 | main | lite |
|---|---|---|
| clip.mkv.create.task.info.dropped_frames | 0 | 0 |
| clip.mkv.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| clip.mkv.create.task.info.processed_frames | 0 | 0 |
| clip.mkv.final.info.dropped_frames | 0 | 0 |
| clip.mkv.final.info.elapsed_seconds | 0.0 | 0.0 |
| clip.mkv.final.info.processed_frames | 0 | 0 |
| clip.mkv.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [689.72, 'processing', 'run', False, 2, None, 0], [707.74, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [677.4, 'processing', 'run', False, 2, None, 0], [677.93, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| clip.mov.create.task.info.dropped_frames | 0 | 0 |
| clip.mov.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| clip.mov.create.task.info.processed_frames | 0 | 0 |
| clip.mov.final.info.dropped_frames | 0 | 0 |
| clip.mov.final.info.elapsed_seconds | 0.0 | 0.0 |
| clip.mov.final.info.processed_frames | 0 | 0 |
| clip.mov.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [690.5, 'processing', 'run', False, 2, None, 0], [708.57, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [677.93, 'processing', 'run', False, 2, None, 0], [698.81, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| garbage.mp4.create.task.info.dropped_frames | 0 | 0 |
| garbage.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| garbage.mp4.create.task.info.processed_frames | 0 | 0 |
| garbage.mp4.final.info.dropped_frames | 0 | 0 |
| garbage.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| garbage.mp4.final.info.processed_frames | 0 | 0 |
| garbage.mp4.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [708.57, 'processing', 'run', False, 2, None, 0], [726.3, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [698.81, 'processing', 'run', False, 2, None, 0], [719.91, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| long-duration.mp4.create.task.info.dropped_frames | 0 | 0 |
| long-duration.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| long-duration.mp4.create.task.info.processed_frames | 0 | 0 |
| long-duration.mp4.final.info.dropped_frames | 0 | 0 |
| long-duration.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| long-duration.mp4.final.info.processed_frames | 0 | 0 |
| long-duration.mp4.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [726.3, 'processing', 'run', False, 2, None, 0], [744.06, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [716.53, 'processing', 'run', False, 2, None, 0], [736.81, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| mp2-audio.mp4.create.task.info.dropped_frames | 0 | 0 |
| mp2-audio.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| mp2-audio.mp4.create.task.info.processed_frames | 0 | 0 |
| mp2-audio.mp4.final.info.dropped_frames | 0 | 0 |
| mp2-audio.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| mp2-audio.mp4.final.info.processed_frames | 0 | 0 |
| mp2-audio.mp4.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [689.72, 'processing', 'run', False, 2, None, 0], [690.5, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [719.91, 'processing', 'run', False, 2, None, 0], [740.77, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| two-video.mp4.create.task.info.dropped_frames | 0 | 0 |
| two-video.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| two-video.mp4.create.task.info.processed_frames | 0 | 0 |
| two-video.mp4.final.info.dropped_frames | 0 | 0 |
| two-video.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| two-video.mp4.final.info.processed_frames | 0 | 0 |
| two-video.mp4.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [725.78, 'processing', 'run', False, 2, None, 0], [744.06, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [695.89, 'processing', 'run', False, 2, None, 0], [716.53, 'failed', 'run', False, 3, 'processing_failed', 0]] |
| wide.mp4.create.task.info.dropped_frames | 0 | 0 |
| wide.mp4.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| wide.mp4.create.task.info.processed_frames | 0 | 0 |
| wide.mp4.final.info.dropped_frames | 0 | 0 |
| wide.mp4.final.info.elapsed_seconds | 0.0 | 0.0 |
| wide.mp4.final.info.processed_frames | 0 | 0 |
| wide.mp4.trace.info.trace | [[687.89, 'queued', 'run', False, 1, None, 0], [707.74, 'processing', 'run', False, 2, None, 0], [725.78, 'failed', 'run', False, 3, 'processing_failed', 0]] | [[674.02, 'queued', 'run', False, 1, None, 0], [677.4, 'processing', 'run', False, 2, None, 0], [695.89, 'failed', 'run', False, 3, 'processing_failed', 0]] |

</details>

<details><summary>VID-09（20 项）</summary>

| 字段 | main | lite |
|---|---|---|
| after1.create.task.info.dropped_frames | 0 | 0 |
| after1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| after1.create.task.info.processed_frames | 0 | 0 |
| after1.final.info.elapsed_seconds | 28.742131357081 | 19.112173546106 |
| after1.trace.info.trace | [[767.96, 'queued', 'run', False, 1, None, 0], [770.31, 'processing', 'run', False, 2, None, 0], [789.55, 'processing', 'run', False, 2, None, 2], [789.81, 'processing', 'run', False, 2, None, 5], [79… | [[768.44, 'queued', 'run', False, 1, None, 0], [772.86, 'processing', 'run', False, 2, None, 0], [794.97, 'processing', 'run', False, 2, None, 4], [795.75, 'processing', 'run', False, 2, None, 7], [79… |
| after2.create.task.info.dropped_frames | 0 | 0 |
| after2.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| after2.create.task.info.processed_frames | 0 | 0 |
| after2.final.info.elapsed_seconds | 27.964594044024 | 19.009774754988 |
| after2.trace.info.trace | [[767.96, 'queued', 'run', False, 1, None, 0], [770.31, 'processing', 'run', False, 2, None, 0], [789.81, 'processing', 'run', False, 2, None, 3], [790.07, 'processing', 'run', False, 2, None, 6], [79… | [[768.44, 'queued', 'run', False, 1, None, 0], [772.86, 'processing', 'run', False, 2, None, 0], [794.97, 'processing', 'run', False, 2, None, 4], [795.75, 'processing', 'run', False, 2, None, 7], [79… |
| cancel.task.info.dropped_frames | 0 | 0 |
| cancel.task.info.elapsed_seconds | 1.7612590629142 | 1.3870724528097 |
| cancel.task.info.processed_frames | 3 | 4 |
| cancelled.create.task.info.dropped_frames | 0 | 0 |
| cancelled.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| cancelled.create.task.info.processed_frames | 0 | 0 |
| cancelled.final.info.dropped_frames | 0 | 0 |
| cancelled.final.info.elapsed_seconds | 1.7612590629142 | 1.3870724528097 |
| cancelled.final.info.processed_frames | 3 | 4 |
| cancelled.trace.info.trace | [[744.82, 'queued', 'run', False, 1, None, 0], [745.08, 'processing', 'run', False, 2, None, 0], [763.59, 'processing', 'run', False, 2, None, 3], [763.61, 'processing', 'cancelled', False, 3, None, 3… | [[741.52, 'queued', 'run', False, 1, None, 0], [742.56, 'processing', 'run', False, 2, None, 0], [764.62, 'processing', 'run', False, 2, None, 4], [764.64, 'processing', 'cancelled', False, 3, None, 4… |

</details>

<details><summary>STR-01（30 项）</summary>

| 字段 | main | lite |
|---|---|---|
| create.task.info.dropped_frames | 0 | 0 |
| create.task.info.elapsed_seconds | 0.0 | 0.0 |
| create.task.info.processed_frames | 0 | 0 |
| lifecycle.final.info.dropped_frames | 0 | 0 |
| lifecycle.final.info.elapsed_seconds | 23.118120706873 | 17.080902507063 |
| lifecycle.final.info.processed_frames | 356 | 358 |
| lifecycle.notify.info.count | 4 | 4 |
| lifecycle.notify.info.states | ['connecting', 'running', 'running', 'stopped'] | ['connecting', 'running', 'running', 'stopped'] |
| lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| lifecycle.stop.task.info.elapsed_seconds | 21.272970150923 | 16.330375944031 |
| lifecycle.stop.task.info.processed_frames | 324 | 341 |
| lifecycle.trace.info.trace | [[823.52, 'queued', 'run', False, 1, None], [825.35, 'connecting', 'run', False, 2, None], [830.82, 'running', 'run', True, 3, None], [847.61, 'running', 'stopped', False, 4, None], [848.91, 'stopped'… | [[819.07, 'queued', 'run', False, 1, None], [822.96, 'connecting', 'run', False, 2, None], [825.3, 'running', 'run', True, 3, None], [839.45, 'running', 'stopped', False, 4, None], [840.5, 'stopped', … |
| playback_after_stop.info.keyframes | None | None |
| playback_after_stop.info.size | [None, None] | [None, None] |
| playback_after_stop.info.video_packets | None | None |
| playback_first.info.keyframes | 8 | 8 |
| playback_first.info.size | [640, 480] | [640, 480] |
| playback_first.info.video_packets | 199 | 202 |
| playback_reconnect.info.keyframes | 5 | 5 |
| playback_reconnect.info.size | [640, 480] | [640, 480] |
| playback_reconnect.info.video_packets | 135 | 137 |
| replay.view.task.info.dropped_frames | 0 | 0 |
| replay.view.task.info.elapsed_seconds | 0.0 | 0.0 |
| replay.view.task.info.processed_frames | 0 | 0 |
| running.info.dropped_frames | 0 | 0 |
| running.info.elapsed_seconds | 4.3647329718806 | 1.9621583451517 |
| running.info.processed_frames | 0 | 0 |
| stop_again.task.info.dropped_frames | 0 | 0 |
| stop_again.task.info.elapsed_seconds | 23.118120706873 | 17.080902507063 |
| stop_again.task.info.processed_frames | 356 | 358 |

</details>

<details><summary>STR-02（63 项）</summary>

| 字段 | main | lite |
|---|---|---|
| audio_off.create.task.info.dropped_frames | 0 | 0 |
| audio_off.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| audio_off.create.task.info.processed_frames | 0 | 0 |
| audio_off.lifecycle.final.info.dropped_frames | 0 | 0 |
| audio_off.lifecycle.final.info.elapsed_seconds | 10.133090414107 | 9.2153586740606 |
| audio_off.lifecycle.final.info.processed_frames | 136 | 177 |
| audio_off.lifecycle.notify.info.count | 0 | 0 |
| audio_off.lifecycle.notify.info.states | [] | [] |
| audio_off.lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| audio_off.lifecycle.stop.task.info.elapsed_seconds | 9.2632970151026 | 7.0771836729255 |
| audio_off.lifecycle.stop.task.info.processed_frames | 127 | 121 |
| audio_off.lifecycle.trace.info.trace | [[945.37, 'queued', 'run', False, 1, None], [945.64, 'connecting', 'run', False, 2, None], [947.46, 'running', 'run', True, 3, None], [955.27, 'running', 'stopped', False, 4, None], [956.05, 'stopped'… | [[938.85, 'queued', 'run', False, 1, None], [943.53, 'connecting', 'run', False, 2, None], [945.86, 'running', 'run', True, 3, None], [951.88, 'running', 'stopped', False, 4, None], [953.44, 'stopped'… |
| audio_off.playback.info.keyframes | 5 | 5 |
| audio_off.playback.info.size | [640, 480] | [640, 480] |
| audio_off.playback.info.video_packets | 123 | 147 |
| interval1.create.task.info.dropped_frames | 0 | 0 |
| interval1.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| interval1.create.task.info.processed_frames | 0 | 0 |
| interval1.lifecycle.final.info.dropped_frames | 0 | 0 |
| interval1.lifecycle.final.info.elapsed_seconds | 21.114746036939 | 22.198119397042 |
| interval1.lifecycle.final.info.processed_frames | 346 | 467 |
| interval1.lifecycle.notify.info.count | 0 | 0 |
| interval1.lifecycle.notify.info.states | [] | [] |
| interval1.lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| interval1.lifecycle.stop.task.info.elapsed_seconds | 20.109173419885 | 21.612681150204 |
| interval1.lifecycle.stop.task.info.processed_frames | 330 | 460 |
| interval1.lifecycle.trace.info.trace | [[851.27, 'queued', 'run', False, 1, None], [855.42, 'connecting', 'run', False, 2, None], [856.99, 'running', 'run', True, 3, None], [876.04, 'running', 'stopped', False, 4, None], [877.08, 'stopped'… | [[842.86, 'queued', 'run', False, 1, None], [848.05, 'connecting', 'run', False, 2, None], [851.16, 'running', 'run', True, 3, None], [869.78, 'running', 'stopped', False, 4, None], [870.56, 'stopped'… |
| interval1.playback.info.keyframes | 5 | 6 |
| interval1.playback.info.size | [640, 480] | [640, 480] |
| interval1.playback.info.video_packets | 128 | 153 |
| interval3_template.create.task.info.dropped_frames | 0 | 0 |
| interval3_template.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| interval3_template.create.task.info.processed_frames | 0 | 0 |
| interval3_template.lifecycle.final.info.dropped_frames | 0 | 0 |
| interval3_template.lifecycle.final.info.elapsed_seconds | 44.398882504087 | 45.07464076113 |
| interval3_template.lifecycle.final.info.processed_frames | 1039 | 1119 |
| interval3_template.lifecycle.notify.info.count | 0 | 0 |
| interval3_template.lifecycle.notify.info.states | [] | [] |
| interval3_template.lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| interval3_template.lifecycle.stop.task.info.elapsed_seconds | 43.235679016914 | 43.70285027707 |
| interval3_template.lifecycle.stop.task.info.processed_frames | 1015 | 1089 |
| interval3_template.lifecycle.trace.info.trace | [[863.82, 'running', 'run', True, 3, None], [899.15, 'running', 'stopped', False, 4, None], [899.93, 'stopped', 'stopped', False, 5, None]] | [[857.22, 'running', 'run', True, 3, None], [892.63, 'running', 'stopped', False, 4, None], [893.93, 'stopped', 'stopped', False, 5, None]] |
| interval3_template.playback.info.keyframes | 6 | 6 |
| interval3_template.playback.info.size | [640, 480] | [640, 480] |
| interval3_template.playback.info.video_packets | 142 | 147 |
| mosaic_bitrate.create.task.info.dropped_frames | 0 | 0 |
| mosaic_bitrate.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| mosaic_bitrate.create.task.info.processed_frames | 0 | 0 |
| mosaic_bitrate.lifecycle.final.info.dropped_frames | 0 | 0 |
| mosaic_bitrate.lifecycle.final.info.elapsed_seconds | 67.269529373152 | 68.327689935919 |
| mosaic_bitrate.lifecycle.final.info.processed_frames | 977 | 990 |
| mosaic_bitrate.lifecycle.notify.info.count | 0 | 0 |
| mosaic_bitrate.lifecycle.notify.info.states | [] | [] |
| mosaic_bitrate.lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| mosaic_bitrate.lifecycle.stop.task.info.elapsed_seconds | 65.941855600104 | 67.46049430687 |
| mosaic_bitrate.lifecycle.stop.task.info.processed_frames | 959 | 976 |
| mosaic_bitrate.lifecycle.trace.info.trace | [[869.24, 'running', 'run', True, 3, None], [922.0, 'running', 'stopped', False, 4, None], [923.3, 'stopped', 'stopped', False, 5, None]] | [[863.15, 'running', 'run', True, 3, None], [915.99, 'running', 'stopped', False, 4, None], [916.77, 'stopped', 'stopped', False, 5, None]] |
| mosaic_bitrate.playback.info.keyframes | 6 | 6 |
| mosaic_bitrate.playback.info.size | [960, 268] | [960, 268] |
| mosaic_bitrate.playback.info.video_packets | 100 | 98 |
| stop_queued.task.info.dropped_frames | 0 | 0 |
| stop_queued.task.info.elapsed_seconds | 0.0 | 0.0 |
| stop_queued.task.info.processed_frames | 0 | 0 |

</details>

<details><summary>STR-03（9 项）</summary>

| 字段 | main | lite |
|---|---|---|
| unreachable.final.info.dropped_frames | 0 | 0 |
| unreachable.final.info.elapsed_seconds | 0.0026948449667543 | 0.0023095340002328 |
| unreachable.final.info.processed_frames | 0 | 0 |
| unreachable.notify.info.count | 10 | 9 |
| unreachable.notify.info.states | ['connecting', 'recovering', 'recovering', 'recovering', 'connecting', 'recovering', 'recovering', 'recovering', 'recovering', 'stopped'] | ['recovering', 'recovering', 'recovering', 'recovering', 'connecting', 'recovering', 'recovering', 'recovering', 'stopped'] |
| unreachable.stop.task.info.dropped_frames | 0 | 0 |
| unreachable.stop.task.info.elapsed_seconds | 0.0026948449667543 | 0.0023095340002328 |
| unreachable.stop.task.info.processed_frames | 0 | 0 |
| unreachable.trace.info.trace | [[1163.97, 'queued', 'run', False, 1, None], [1167.35, 'recovering', 'run', False, 3, 'source_unreachable'], [1168.39, 'connecting', 'run', False, 4, 'source_unreachable'], [1168.65, 'recovering', 'ru… | [[1162.27, 'queued', 'run', False, 1, None], [1165.15, 'recovering', 'run', False, 3, 'source_unreachable'], [1166.19, 'connecting', 'run', False, 4, 'source_unreachable'], [1166.45, 'recovering', 'ru… |

</details>

<details><summary>STR-04（11 项）</summary>

| 字段 | main | lite |
|---|---|---|
| drop.info.running_after_restore_s | 4.5 | 3.4 |
| lifecycle.final.info.dropped_frames | 0 | 0 |
| lifecycle.final.info.elapsed_seconds | 12.862380156061 | 10.094499527011 |
| lifecycle.final.info.processed_frames | 209 | 214 |
| lifecycle.notify.info.count | 14 | 14 |
| lifecycle.notify.info.states | ['connecting', 'running', 'recovering', 'recovering', 'recovering', 'recovering', 'connecting', 'running', 'connecting', 'recovering', 'connecting', 'running', 'running', 'stopped'] | ['connecting', 'running', 'recovering', 'recovering', 'recovering', 'recovering', 'connecting', 'running', 'connecting', 'recovering', 'connecting', 'running', 'running', 'stopped'] |
| lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| lifecycle.stop.task.info.elapsed_seconds | 10.930218520109 | 8.5835384370293 |
| lifecycle.stop.task.info.processed_frames | 179 | 158 |
| lifecycle.trace.info.trace | [[1212.1, 'queued', 'run', False, 1, None], [1212.36, 'connecting', 'run', False, 2, None], [1214.18, 'running', 'run', True, 3, None], [1228.03, 'recovering', 'run', False, 5, 'source_unreachable'], … | [[1210.55, 'queued', 'run', False, 1, None], [1215.22, 'connecting', 'run', False, 2, None], [1219.63, 'running', 'run', True, 3, None], [1231.16, 'connecting', 'run', False, 6, 'source_unreachable'],… |
| stall.info.running_after_restore_s | 5.8 | 3.1 |

</details>

<details><summary>STR-05（12 项）</summary>

| 字段 | main | lite |
|---|---|---|
| create.task.info.dropped_frames | 0 | 0 |
| create.task.info.elapsed_seconds | 0.0 | 0.0 |
| create.task.info.processed_frames | 0 | 0 |
| unreachable_publish.final.info.dropped_frames | 0 | 0 |
| unreachable_publish.final.info.elapsed_seconds | 2.7443110549357 | 2.4662479162216 |
| unreachable_publish.final.info.processed_frames | 0 | 0 |
| unreachable_publish.notify.info.count | 12 | 12 |
| unreachable_publish.notify.info.states | ['connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'recovering', 'stopped'] | ['connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'connecting', 'recovering', 'recovering', 'stopped'] |
| unreachable_publish.stop.task.info.dropped_frames | 0 | 0 |
| unreachable_publish.stop.task.info.elapsed_seconds | 2.7443110549357 | 2.4662479162216 |
| unreachable_publish.stop.task.info.processed_frames | 0 | 0 |
| unreachable_publish.trace.info.trace | [[1301.6, 'queued', 'run', False, 1, None], [1302.64, 'connecting', 'run', False, 2, None], [1304.72, 'recovering', 'run', False, 3, 'processing_failed'], [1305.76, 'connecting', 'run', False, 4, 'pro… | [[1301.61, 'queued', 'run', False, 1, None], [1305.51, 'connecting', 'run', False, 2, None], [1306.8, 'recovering', 'run', False, 3, 'processing_failed'], [1307.84, 'connecting', 'run', False, 4, 'pro… |

</details>

<details><summary>STR-06（1 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.traces | [[[1344.86, 'stopped', 'stopped', False, 2, None]], [[1344.89, 'queued', 'run', False, 1, None], [1347.74, 'connecting', 'run', False, 2, None], [1347.76, 'connecting', 'stopped', False, 3, None], [13… | [[[1344.73, 'stopped', 'stopped', False, 2, None]], [[1344.75, 'queued', 'run', False, 1, None], [1345.53, 'connecting', 'run', False, 2, None], [1345.54, 'connecting', 'stopped', False, 3, None], [13… |

</details>

<details><summary>STR-07（20 项）</summary>

| 字段 | main | lite |
|---|---|---|
| fresh.final.info.dropped_frames | 0 | 0 |
| fresh.final.info.elapsed_seconds | 3.0090481271036 | 3.9719599850941 |
| fresh.final.info.processed_frames | 28 | 27 |
| fresh.notify.info.count | 0 | 0 |
| fresh.notify.info.states | [] | [] |
| fresh.stop.task.info.dropped_frames | 0 | 0 |
| fresh.stop.task.info.elapsed_seconds | 1.3042470291257 | 1.963770146016 |
| fresh.stop.task.info.processed_frames | 0 | 0 |
| fresh.trace.info.trace | [[1458.34, 'queued', 'run', False, 1, None], [1463.02, 'connecting', 'run', False, 2, None], [1465.1, 'running', 'run', True, 3, None], [1465.12, 'running', 'stopped', False, 4, None], [1466.68, 'stop… | [[1459.28, 'queued', 'run', False, 1, None], [1460.84, 'connecting', 'run', False, 2, None], [1464.22, 'running', 'run', True, 3, None], [1464.24, 'running', 'stopped', False, 4, None], [1465.54, 'sto… |
| info.ready_after_restart_s | 0.1 | 0.1 |
| info.ready_after_start_s | 21.4 | 24.4 |
| killed_task.final.info.dropped_frames | 0 | 0 |
| killed_task.final.info.elapsed_seconds | 2.3223588028923 | 1.6454171780497 |
| killed_task.final.info.processed_frames | 0 | 0 |
| killed_task.notify.info.count | 9 | 9 |
| killed_task.notify.info.states | ['connecting', 'running', 'running', 'recovering', 'connecting', 'running', 'recovering', 'recovering', 'stopped'] | ['connecting', 'running', 'running', 'recovering', 'connecting', 'running', 'recovering', 'recovering', 'stopped'] |
| killed_task.trace.info.trace | [[1359.77, 'queued', 'run', False, 1, None], [1362.89, 'connecting', 'run', False, 2, None], [1364.19, 'running', 'run', True, 3, None], [1374.24, 'running', 'run', False, 4, None], [1393.0, 'recoveri… | [[1354.94, 'queued', 'run', False, 1, None], [1355.47, 'connecting', 'run', False, 2, None], [1357.03, 'running', 'run', True, 3, None], [1367.03, 'running', 'run', False, 4, None], [1385.73, 'recover… |
| stop_without_worker.task.info.dropped_frames | 0 | 0 |
| stop_without_worker.task.info.elapsed_seconds | 2.3223588028923 | 1.6454171780497 |
| stop_without_worker.task.info.processed_frames | 0 | 0 |

</details>

<details><summary>STR-08（12 项）</summary>

| 字段 | main | lite |
|---|---|---|
| lifecycle.final.info.dropped_frames | 0 | 0 |
| lifecycle.final.info.elapsed_seconds | 24.746849729912 | 24.835773088969 |
| lifecycle.final.info.processed_frames | 416 | 563 |
| lifecycle.notify.info.count | 0 | 0 |
| lifecycle.notify.info.states | [] | [] |
| lifecycle.stop.task.info.dropped_frames | 0 | 0 |
| lifecycle.stop.task.info.elapsed_seconds | 23.539510821924 | 24.092280969955 |
| lifecycle.stop.task.info.processed_frames | 397 | 547 |
| lifecycle.trace.info.trace | [[1488.98, 'queued', 'run', False, 1, None], [1493.21, 'connecting', 'run', False, 2, None], [1494.77, 'running', 'run', True, 3, None], [1502.4, 'running', 'run', False, 4, None], [1502.66, 'recoveri… | [[1487.85, 'queued', 'run', False, 1, None], [1490.97, 'connecting', 'run', False, 2, None], [1496.47, 'running', 'run', True, 3, None], [1504.21, 'recovering', 'run', False, 5, 'processing_failed'], … |
| playback.info.keyframes | 5 | 6 |
| playback.info.size | [640, 480] | [640, 480] |
| playback.info.video_packets | 114 | 146 |

</details>

<details><summary>CTL-01（11 项）</summary>

| 字段 | main | lite |
|---|---|---|
| dispatch_after_reconciler.create.task.info.dropped_frames | 0 | 0 |
| dispatch_after_reconciler.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| dispatch_after_reconciler.create.task.info.processed_frames | 0 | 0 |
| dispatch_after_reconciler.final.info.elapsed_seconds | 0.48414502106607 | 0.72776523814537 |
| dispatch_after_reconciler.trace.info.trace | [[1552.58, 'queued', 'run', False, 1, None, 0], [1573.13, 'processing', 'run', False, 2, None, 0], [1573.65, 'succeeded', 'run', True, 3, None, 1]] | [[1555.83, 'queued', 'run', False, 1, None, 0], [1571.34, 'processing', 'run', False, 2, None, 0], [1571.86, 'succeeded', 'run', True, 3, None, 1]] |
| info.api_ready_after_restart_s | 3.3 | 3.3 |
| video_across_api_restart.create.task.info.dropped_frames | 0 | 0 |
| video_across_api_restart.create.task.info.elapsed_seconds | 0.0 | 0.0 |
| video_across_api_restart.create.task.info.processed_frames | 0 | 0 |
| video_across_api_restart.final.info.elapsed_seconds | 24.097212583059 | 11.112915341044 |
| video_across_api_restart.trace.info.trace | [[1583.11, 'queued', 'run', False, 1, None, 0], [1588.06, 'processing', 'run', False, 2, None, 0], [1592.69, 'processing', 'run', False, 2, None, 54], [1592.95, 'processing', 'run', False, 2, None, 57… | [[1581.25, 'queued', 'run', False, 1, None, 0], [1586.17, 'processing', 'run', False, 2, None, 0], [1590.74, 'processing', 'run', False, 2, None, 122], [1591.0, 'processing', 'run', False, 2, None, 12… |

</details>

<details><summary>RES-01（1 项）</summary>

| 字段 | main | lite |
|---|---|---|
| info.gpu_memory_used | 16491 MiB<br>23751 MiB<br>23751 MiB<br>23793 MiB<br>26739 MiB<br>26129 MiB<br>25185 MiB<br>27832 MiB | 16491 MiB<br>23751 MiB<br>23751 MiB<br>20917 MiB<br>26739 MiB<br>26129 MiB<br>25185 MiB<br>27832 MiB |

</details>

## 5. 评审要求追溯

| 要求 | 用例 | 结论 |
|---|---|---|
| API 参数、默认值、响应结构、状态码、错误码 | DEP-01、API-01、API-02、IMG-01、IMG-02、IMG-03、IMG-06、IMG-07、VID-01、VID-04、STR-01、STR-02 | 存在不一致或前提问题：DEP-01、VID-04 |
| 任务创建/运行/查询/停止/取消、状态流转、终态 | IMG-01、FILE-11、FILE-12、FILE-13、FILE-15、VID-01、VID-09、STR-01、STR-02、STR-06、CTL-01 | 存在不一致或前提问题：FILE-11 |
| 持久化记录（经 API 可达的记录；可选 Redis 只读快照） | IMG-01、IMG-06、IMG-07、VID-01、STR-01、RES-01 | 已执行且一致 |
| 通知触发、相对业务事件的时序、条数、格式、字段语义（漏发/重复） | IMG-01、IMG-03、IMG-06、IMG-08、FILE-10、FILE-11、FILE-12、FILE-14、VID-01、VID-09、STR-01、STR-04、CTL-01 | 存在不一致或前提问题：FILE-11、STR-04 |
| 调度与派发 | IMG-07、FILE-11、FILE-14、VID-06、STR-02、STR-07、CTL-01 | 存在不一致或前提问题：FILE-11、VID-06、STR-07 |
| 并发与槽位 | IMG-07、VID-06、STR-02 | 存在不一致或前提问题：VID-06 |
| 完成/失败/取消后的资源释放 | API-02、IMG-01、IMG-08、FILE-11、FILE-12、FILE-14、FILE-15、VID-07、VID-09、STR-01、STR-07、RES-01 | 存在不一致或前提问题：FILE-11、STR-07 |
| 异常处理 | API-01、API-02、IMG-04、IMG-05、IMG-08、IMG-09、FILE-10、FILE-14、FILE-15、VID-05、VID-07、VID-08、STR-03、STR-05、STR-07 | 存在不一致或前提问题：VID-08、STR-03、STR-05、STR-07 |
| 重试（文件不重试、流退避重试） | IMG-08、FILE-14、VID-07、STR-03、STR-04 | 存在不一致或前提问题：STR-03、STR-04 |
| 流断线重连 | STR-03、STR-04、STR-07、STR-08、STR-09 | 存在不一致或前提问题：STR-03、STR-04、STR-07、STR-08 |
| 主动停止后的行为 | STR-01、STR-03、STR-04、STR-05、STR-06、STR-07 | 存在不一致或前提问题：STR-03、STR-04、STR-05、STR-07 |
| I/O 协议（HTTP 上传/下载、RTSP 拉流与输出、AMQP） | IMG-01、IMG-03、FILE-10、VID-01、VID-04、STR-01、STR-02、STR-05、STR-08 | 存在不一致或前提问题：VID-04、STR-05、STR-08 |
| 文件格式（输出容器、编码、尺寸、帧数、音轨、元数据） | IMG-01、IMG-02、IMG-03、IMG-04、IMG-05、IMG-09、VID-01、VID-02、VID-03、VID-04、VID-05、VID-08 | 存在不一致或前提问题：VID-04、VID-08 |
| 存储路径（结果文件名、可选 MEDIA_DIR 目录结构） | API-02、IMG-01、VID-01 | 已执行且一致 |
| 配置语义（两边生效配置差异、DEBUG=false 下诊断面关闭） | DEP-01、API-01 | 存在不一致或前提问题：DEP-01 |
| 运行时确认后端已加载、提交 SHA、配置差异 | DEP-01 | 存在不一致或前提问题：DEP-01 |

## 6. 未覆盖项

### 6.1 设计上不覆盖（原因）

| 编号 | 内容 | 原因 | 合并的候选用例 |
|---|---|---|---|
| NC-CAP | 容量上限 429（FILE/STREAM_TASK_LIMIT、MESSAGE_LIMIT、NOTIFICATION_LIMIT） | 需要改测试环境配置或制造上百个活跃任务；两边配置不变时上限与后端无关，本轮不改环境文件。 | X-57、IMG-F-09、V-F09 |
| NC-DISK | 磁盘水位/磁盘满、上传超 2GiB、Redis 不可用 | 需要填满共享磁盘或中断宿主机共用的 Redis，会影响其他服务；超 2GiB 上传耗时过长。413 边界由 API-01 的 20MiB 图片覆盖。 | IMG-F-12、V-F10 |
| NC-FAULT | 运行期模型/GPU 故障注入（显存压力、ORT 运行错误） | 没有可控的故障注入手段；在共享 GPU 上制造显存压力会影响其他用户。 | LS-F14、X-58 |
| NC-EXTPUB | 外部 RTSP/RTMP 推流成功路径与停止确认 | 需要白名单内可接收推流的外部 RTSP/RTMP 服务；回放 MediaMTX 只允许回放路径发布。不可达路径由 STR-05 覆盖。 | LS-N04、LS-N05、LS-I07 |
| NC-RTMPIN | RTMP 输入源 | 测试环境没有 RTMP 源服务。 | LS-N06 |
| NC-SRCCODEC | HEVC 源与不支持的音频编码源 | 回放容器只提供 H.264 录像；需要另建 HEVC/Opus RTSP 源。 | LS-F04、LS-F05 |
| NC-RESSWITCH | 断源后以不同分辨率恢复 | TCP 代理无法在同一路径上切换上游分辨率；需要可控推流端。 | LS-F08 |
| NC-ROTATE | 带旋转元数据的视频 | PyAV 没有稳定写入 displaymatrix 的接口，宿主机/镜像不保证有 ffmpeg 命令。 | V-N08 |
| NC-DEBUG | DEBUG=true 下的诊断差异 | 评审要求的基线是生产配置 DEBUG=false；DEBUG=false 下诊断面关闭由 API-01 覆盖。 | X-53 |
| NC-LITECFG | lite 配置错误时的启动失败面 | 需要改测试环境文件制造错误配置，且是 lite 独有面，main 无对应行为可比。 | X-54 |
| NC-YUNET | 缺 YuNet 模型目录的行为证明 | 需要复制并改动模型目录；运行时证明改用容器环境变量加容器内预检（DEP-01）。 | X-01 |
| NC-REDEPLOY | 运行中重新部署 | 部署会切换代码版本，破坏同一轮内 main/lite 的对照前提。 | X-56 |

### 6.2 本轮运行时未执行或部分未覆盖

- STR-09：main 未执行：未设置 --long-seconds；lite 未执行：未设置 --long-seconds
