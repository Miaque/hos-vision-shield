# P0 A：局部人脸诊断候选

## 变更

模型、裁剪、缩放、阈值和复核工作量保持原样。新增内容仅在独立的显式 profiling 进程启用：

- `host`：墙钟计时，包含复核请求/父请求、帧、目标框、首次 ROI 缩放前后尺寸、模型输入 shape/dtype、会话/provider，以及首次观察的局部 shape 和局部 shape 切换。
- `local-face`：对实际 NumPy 局部 ORT 调用打开 CUDA 追踪，仅保存前面遇到的至多三次 >500ms 调用；其余 trace 不落盘。槽位 64/424/768 与真实调用序号分别记录。
- 请求关联号不是持久轨迹 ID；现有轨迹没有这样的 ID，不伪造跨帧身份。
- 记录下载、NumPy、resize、既有准备/后处理及 ORT 阶段；下载墙钟含同步。完整 trace 用于区分 CUDA 计算、同步、分配和传输，不能用 host time 直接称 GPU 计算时间。
- 各组补充 P99/max 与 >500ms/>1000ms 计数；摘要最多保留八条最长局部调用。
- 快速调用也要先跟踪才能知道它是否慢。因此此模式会扰动耗时，只用于单独采样实验。普通 `host` 不开设备 profiler，普通业务路径不安装这些观察器。

CLI 不连接 Redis/API，不创建业务任务：

```powershell
# PowerShell：诊断脚本要求进程环境显式启用 DEBUG，脚本不再覆盖此开关。
$env:DEBUG='true'
python scripts/profile-local-clip.py <固定原始MP4> <新证据目录> --models <已有模型目录> --mode host
python scripts/profile-local-clip.py <同一MP4> <另一个新证据目录> --models <同一模型目录> --mode local-face
```

API 沿用视频上传的 `X-Detection-Profile`，新增 `local-face` 枚举。仍仅 DEBUG 可用、仅视频、仅 quality_yolo/CUDA，任务目录和 trace 大小保护不变。

## 本机验证（2026-10-28）

固定原始短片为 440 帧、960×268、无音频。SHA256：`5b60318c58c8530502bda305f89de1888417b2f701a40dc949bcae4a233d562c`。硬件为 GTX 1080，不是 RTX 6000 Ada。

- 原始 `host` 与新增 `host`、新增 `local-face` 三份输出 MP4 编码字节完全一致；完整 440 帧、尺寸及递增 PTS 校验通过。
- forward 次数均为：主人脸 1174、主车牌 152、补人脸 925、补车牌 452，没有通过减少模型工作量改善指标。
- 925 次补人脸调用中的 45 次走当前目标 NumPy/动态 ORT 局部路径，其余主要为 Tensor/固定执行路径。
- 新 `host` 的 45 次局部 ORT：P50 3.217ms，P95 36.230ms，P99 42.081ms，max 44.438ms，>500ms 与 >1000ms 均为 0。
- `local-face` 追踪同样 45 次实际局部调用，没有保留 >500ms trace，明确返回 `partial`，不当作捕获 RTX 长尾成功。
- 真实 CUDA 校准把保留阈值在测试进程内临时设为 0，已验证采到实际 NumPy 输入、CUDA provider、HtoD 与相关 kernel；该测试不证明秒级问题已复现。
- 849 项 unit 通过、96 项既有 GPU 用例按原条件跳过；另显式 CUDA 校准 1 项通过，静音/AAC/VFR/推理失败关闭等真实媒体 4 项通过。

两轮诊断运行时间存在较大波动。当前没有算法优化，不能把时间差当吞吐收益，也不能据本机无秒级样本宣布 RTX 已修复。

## ORT 节点采样

`local-face` 独立诊断额外建立一份相同模型、会话选项和 CUDA provider 选项的局部动态会话，只开启 ORT 原生 profiling。最多记录前 64 次局部调用，结束后检查 32 MiB 文件预算，按实际 `run` 序号把采样调用关联到 ORT 的 `model_run`，每次最多返回 8 个最慢算子。超过 64 次后出现的 CUDA 样本可能没有节点详情；`host` 和普通处理不启用此机制。

P0 B 曾在这份诊断副本中将 `cudnn_conv_algo_search` 临时改为 `DEFAULT`，并让 host 使用同一副本，分别排除 CUDA profiler 和 ORT 本体耗时。实验标签保留这些对照，不把采样 FPS 当性能收益。

当前候选撤回诊断中的算法覆盖及 host 会话重建：host 再次仅记录墙钟，local-face 按实际会话的选项建立副本。常规 NumPy 动态人脸会话在计算能力主版本 >=8 使用 DEFAULT；旧 GPU、固定形状 Tensor 会话和车牌会话保持 HEURISTIC。权重、输入、CUDA provider、TF32 禁用设置、阈值及复核规则保持原样。该候选需通过无 profiling 的 RTX 对照才可采纳。

这是算子的主机墙钟时间，包含准备、提交和等待，不能当作纯 GPU 时间。API 既有 trace 仍为 CUDA 事件，节点摘要位于 `device_samples[].ort_top_nodes`。依据 [ORT profiling 文档](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)，profiling 必须在创建会话前启用，因此诊断会话保持新建；不把额外采样实验的 FPS 当性能收益。
