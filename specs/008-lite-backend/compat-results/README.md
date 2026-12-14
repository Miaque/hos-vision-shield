# main 与 lite 业务兼容对照：2026-12-14 测试服务器实测结果

方法见 `../business-compat-regression.md`。本目录存放工具生成的完整报告，以及对报告中“不一致”逐项复核的结论。

## 1. 跑了哪几轮

同一台测试服务器，同一张卡（3 号），同一份素材清单（sha256 `e886beba…`），同一个回归工具。四轮按顺序先后执行，不是同时跑。

| 轮次 | 部署 | 后端 | 用途 | 结果文件（在服务器上） |
|---|---|---|---|---|
| main-nvdecfail | main `d023531` | quality_yolo | 作废的基线（见第 4 节第 1 条），只拿来当 main 对照轮 | `main-nvdecfail.json` |
| main | main `d023531` | quality_yolo | 基线 | `main.json` |
| branch_qy | 分支 `a9ac75a` | quality_yolo（默认） | 本分支不启用 lite 时与 main 是否一致 | `branch_qy.json` |
| lite | 分支 `a9ac75a` | **lite** | 审查意见二要求的对照 | `lite.json` |

- 每轮 38 个用例：37 个执行，1 个未执行（长稳用例 STR-09，需要显式给 `--long-seconds`）。
- 运行时后端证明：每轮都通过 Docker 读取 worker 容器的环境变量，并在容器内跑一次模型预检，两者都和期望后端一致才算数。lite 轮两个 worker 的 `lite_providers` 都是两个 `CUDAExecutionProvider`。
- 报告：`report-main-vs-lite.md`（审查意见二要的表），`report-main-vs-branch_qy.md`（默认后端）。两份报告都带 `--control main-nvdecfail.json`：某个字段 main 自己两轮的取值就不同，且 lite 的取值等于对照轮取值时，这个差异记为“main 自身波动”，不计入不一致。

## 2. 结论

**启用 lite 后，接口、任务状态与终态、错误码、通知、调度与槽位、资源回收、重试/重连/停止、输入输出格式，都与 main 一致。** 打码框和像素允许不同，没有参与比较。

工具给出的判定是：一致 26，一致（差异属 main 自身波动）1，不一致 10，未执行 1。这 10 个“不一致”逐项复核后分为三类，都不是 lite 或本分支代码引起的：

| 类别 | 涉及用例 | 差异字段 | 复核结论 |
|---|---|---|---|
| A. 新增配置项的生效值 | DEP-01 | `GPU_OUTPUT_THREAD`：main 没有这个变量，分支是 `true` | **唯一真实的配置差异，预期内**。本分支在 compose 里新增了这个变量，默认 `false`（`compose.yaml:18`）。测试环境的 `.env.compose.test` 设了 `true`，所以测试环境的分支走输出线程路径；生产不设就和 main 相同。 |
| B. 派发时序 | FILE-11、VID-04、VID-06、VID-08 | `dispatch_pending`、`trace.time.dispatch_s` | 时序波动。派发由 reconciler 每 5 秒扫描一次完成（`config.py:103`、`jobs/reconcile.py`）。几个任务同时排队时谁先拿到空槽位、排队任务在被取消前有没有被扫到，都取决于扫描时机。`jobs/`、`api/` 在两个版本间没有任何改动。 |
| C. 流统计里的可选计数、重试间隔观测 | STR-03、STR-04、STR-05、STR-07、STR-08 | `stats_fields` 里是否出现音频计数；`retry_intervals_s` | 观测波动。`recovered_audio_packets` / `unanchored_audio_packets` 值为 0 时不输出（`api/schemas.py:102-103`），出不出现取决于这一段流里有没有补过音频包。重试间隔的代码是 `min(30, 2 ** min(retry, 5))`（`jobs/tasks.py`），两个版本相同；工具靠轮询状态来测间隔，测到几次、每次多长取决于轮询和停止时机。 |

### 2.1 B、C 两类的跨轮取值

四轮的取值放在一起看，main 自己两轮之间的差别和 main 与分支之间的差别是同一个量级。

| 字段 | main-nvdecfail | main | branch_qy | lite |
|---|---|---|---|---|
| FILE-11 排队后被取消的任务 `dispatch_pending` | 不适用（见下） | False | True | True |
| STR-03 `retry_intervals_s` | [15.3] | [1.0] | [3.1, 3.9] | [1.0, 14.3] |
| STR-03 状态路径 | queued→connecting→recovering→stopped | queued→recovering→connecting→stopped | queued→connecting→recovering→stopped | queued→recovering→connecting→stopped |
| VID-06 video0 / video1 / video2 `dispatch_s` | 2.68 / 19.82 / 2.47 | 5.32 / 5.21 / 31.76 | 30.87 / 1.51 / 1.41 | 25.57 / 4.77 / 4.57 |
| VID-04 url_mosaic `dispatch_s` | 2.61 | 3.39 | 4.65 | 13.01 |
| STR-07 killed_task 的 `stats_fields` 是否带音频计数 | 带 unanchored | 不带 | 不带 | 两个都带 |
| STR-05 unreachable_publish 的 `stats_fields` 是否带音频计数 | 不带 | 两个都带 | 不带 | 带 unanchored |

FILE-11 的说明：
- main-nvdecfail 那一轮，前面占槽位的长视频很快就失败了，排队任务实际被领取运行（`generation=1`），场景不同，所以不适用。
- 其他三轮，排队任务都在 `generation=0`、序号 2 时被取消，状态、终态、通知、资源回收全部相同，只有“取消前 reconciler 有没有扫到它”不同。
- 工具在创建后大约 1 秒取消，reconciler 每 5 秒扫一次，所以扫到（`False`）的概率约 20%、没扫到（`True`）约 80%。main 这一轮正好扫到了。

VID-06 的说明：3 个视频抢 2 个槽位，被挤到第三个的分别是 main 的 video2、branch_qy 和 lite 的 video0。两边“同时处理数不超过槽位”“第三个确实等待”都成立。

## 3. 审查意见二逐项对应

| 要求 | 结果 |
|---|---|
| 部署 main 生产配置与分支 `DETECTION_BACKEND=lite`，同样请求、输入、依赖 | 同一测试服务器、同一素材清单、同一工具；Redis、MediaMTX、RabbitMQ 相同 |
| 确认 lite 确实加载、两个 SHA、配置差异 | 见报告 1.1、1.2 节；SHA：main `d023531`，lite `a9ac75a` |
| API、任务生命周期、通知、DB/调度/并发/资源释放、异常/重试/重连/停止、I/O 协议/格式/路径/配置语义 | 见报告第 5 节。工具标出的“不一致”只有上面三类，复核后都不是行为差异 |
| 图片、离线视频、实时流，正常/失败/中断 | 图片 IMG-01～09、FILE-10～13；离线视频 FILE-14～15、VID-01～09；实时流 STR-01～08；跨类 API-01～02、CTL-01、RES-01 |
| 表格：用例｜main 实际结果｜启用 lite 后实际结果｜是否一致｜证据 | 报告第 2 节 |
| 标出未覆盖项 | 报告第 6 节（设计上不覆盖 12 项及原因；本轮 STR-09 未执行） |
| 动态值按含义比较 | 报告第 4 节开头：任务 id 按出现顺序编号、时间戳只校验格式、时序带容差、遮挡相关字段单列不判 |

## 4. 执行中发现的环境问题

1. **测试环境的 main 跑不了离线视频。** main 的 `compose.test.yaml` 只给 file-worker 映射一张卡，580 驱动下容器内 NVDEC 硬解失败（`InvalidDataError`），所有视频任务都 `processing_failed`。本分支的 `compose.test.yaml` 已经改成整卡映射，和 stream-worker 相同。对照时两个版本都叠加了一份内容相同的 compose 覆盖文件（只改 file-worker 的设备映射）。main-nvdecfail 是叠加覆盖之前跑的那一轮，作废，只拿来当对照轮。
2. 共享服务器上 18080 和 28080 端口被占，工具的素材服务和断流代理改用 `--media-port 38080 --proxy-port 38554`。
3. 测试服务器访问 GitHub 原来配的代理端口已失效，部署时临时改用别的方式拉代码，不影响被测代码。
