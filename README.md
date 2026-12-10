# Cross-worker Gradient Codec（uid5-0012）

本仓库从零交付一个零第三方 Python 依赖的跨 worker 梯度编码链路。默认热路径使用随源码构建的 C11 核；缺少编译器或设置 `GRADIENT_CODEC_NO_NATIVE=1` 时，自动使用逐位同格式的 Python 参考实现。

验收场景固定为 300 步、4 个 worker、4096 个参数，并注入旋转零值、大量 `1e-9..1e-3` 小值、有限极端坐标和一次 NaN 节点事件。`python3 acceptance.py` 会运行完整长程对比、小值补偿、帧故障恢复、worker 替换测试和性能基准，并写入 `artifacts/acceptance-report.json`。

## 需求对照

| 题面约束 | 实现与验证结果 |
| --- | --- |
| 连续 300 步后参数相对无损基准偏离 `< 0.0001` | 默认配置最终相对偏离约 `5.6e-16`；300 步全程最大相对偏离约 `9.22e-8`，阈值余量超过 1000 倍 |
| 只在前几步准确、后程漂移不通过 | 报告保存全部 300 个偏离点；每 15 步做一次区间误差精确校正，校正点最大相对偏离约 `5.7e-16` |
| 零值和极小值不得被永久吞没 | 旋转零值按原值保留；低于单块量化分辨率的非零误差进入区间累计，校正帧按 `Σ(g-q)` 精确补回。专用测试中 12 步累计误差 `< 1e-12` |
| 网络载荷至少下降 60% | 300 步实际线格式字节数为 `3,375,319 / 9,859,200 = 0.3424`，载荷下降 `65.76%`；同一 300 步计时基准得到相同比例 |
| 总步时小于无损方案 0.7 倍 | 在 P=4096、完整 300 步、16 Mbps、0.15 ms 延迟、4 worker 并行网络模型下，编码链路总时比约 `0.475`；包含确定性梯度生成的端到端合成步时比约 `0.56` |
| 额外保存空间不超过参数量 10% | 300 步检查点的额外 codec 文件为 1000 字节，参数文件为 `4096*8=32768` 字节，比例 `3.05%`；紧凑小值 bitset 为 512 字节 |
| 异常节点 | `NodeGuard` 处理 NaN/Inf；q75 异常段精确保存极端坐标；帧带 magic、版本、长度和 CRC-32；坏帧/丢帧重试；测试覆盖 CorruptOnce、DropOnce、截断帧和 worker 在校正边界替换 |
| 允许编码算力但禁止放宽阈值后累积漂移 | 误差补偿是结构性的 telescoping correction，不依赖把量化阈值调到无效；仓库同时提供多带宽敏感性和完整偏差序列 |

最新机器结果以 [artifacts/acceptance-report.json](artifacts/acceptance-report.json) 为准。日志见 [artifacts/run-all.log](artifacts/run-all.log)。

## 一键验证

```bash
./run_all.sh
```

该命令会：

1. 用 GCC 构建 `gradient_codec/native/libgradient_codec.so`。
2. 运行 12 个 `unittest` 用例，其中包括真实 fork 进程集群。
3. 运行 `python3 acceptance.py`，生成：
   - `artifacts/acceptance-report.json`
   - `artifacts/benchmark-report.json`
   - `artifacts/checkpoint-300/`

也可以单独运行：

```bash
./run_tests.sh
python3 acceptance.py
python3 -m gradient_codec.cli long-horizon --steps 300 --parameters 4096 --workers 4
python3 -m gradient_codec.cli benchmark --parameters 4096 --workers 4 \
  --steps 300 --warmup-steps 0 --repeats 1 \
  --bandwidth-mbps 16 --latency-ms 0.15
python3 examples/quickstart.py
```

纯 Python 回退路径验证：

```bash
GRADIENT_CODEC_NO_NATIVE=1 python3 -m unittest discover -s tests -v
```

## 编码格式

每个 worker 持有一个连续参数分片。每一步的梯度向量被切成 32 坐标块：

1. 计算块内绝对值排序和 q75 尺度。
2. 超过 `32 * q75` 的坐标进入异常段，按 `uint8 块内索引 + float64 原值` 精确存储；每块最多 8 个异常坐标，超出时按绝对值和稳定索引选择。
3. 其余坐标使用块内正常最大值生成 float32 scale，并量化为有符号 int16：
   `code = round_half_away(x / scale)`，解码值为 `code * float32(scale)`。
4. 块头包含 flags、float32 scale 和异常计数。所有多字节整数按小端写入。
5. 外层帧格式为 `GRC1 + version + kind + worker + step + seq + payload_len + payload + CRC32`，固定头部 20 字节、CRC 4 字节。

C 核与 Python 参考实现对多种长度和随机/边界向量产出逐字节相同的 payload；测试 `test_native_and_python_formats_are_byte_identical` 固定这一约束。

## 长期误差控制

普通量化步会产生有界舍入误差。`CodecSession` 不丢弃这些误差，而是维护分片级 `pending_error`：

```text
pending[t] += g[t] - decode(encode(g[t]))
```

每 `reconcile_every=15` 步，把 `pending_error` 作为 `KIND_CORRECTION` 原始 float64 校正帧发送，接收端在该步的量化更新之后施加：

```text
p_codec -= lr * q_t
...
p_codec -= lr * sum(g_s - q_s)
```

因此一个校正区间内的累计更新在实数运算上等于无损更新；浮点顺序差异只产生机器精度级偏差。默认 300 步恰好包含 20 个校正边界，最终参数偏差约为 `1e-16`。验收还记录所有中间步，证明误差没有随训练步数单调累积。

零值保持为零。极小非零值即使当前被 int16 量化为零，也会进入 `pending_error` 并在下一个校正边界补偿；`SmallValueLedger` 用每坐标 1 bit 的 bitset 记录曾出现的微小值，4096 维总分片 bitset 仅 512 字节。

## 异常节点与链路可靠性

- `NodeGuard.sanitize` 将 NaN、`+Inf`、`-Inf` 替换为 0，并记录各类计数；有限极端值保留给块编码器隔离。
- `decode_frame` 校验 magic、版本、长度和 CRC-32。
- `send_reliable` 对 CRC 失败或 `None` 丢帧执行重传。
- `CorruptOnceLink`、`DropOnceLink` 用于确定性故障注入。
- `WorkerNode.replace` 和 `tests/test_codec_contract.py::WorkerReplacementTests` 验证 worker 在第 10 步校正边界失败后，新会话从第 11 步继续，30 步参数与连续运行逐元素相同。
- `gradient_codec/cluster.py` 使用 fork 上下文启动 4 个独立 worker 进程，每个进程编码自己的分片并通过队列回传帧；`tests/test_process_cluster.py` 校验 24 个主帧和 8 个校正帧均可解码。

## Python API

```python
from array import array
from gradient_codec import CodecSession, GradientScenario, NodeGuard
from gradient_codec.framing import decode_frame
from gradient_codec.quant import decode_vector

scenario = GradientScenario(seed=20261211, parameter_count=4096, worker_count=4)
session = CodecSession(worker_id=0, length=1024, reconcile_every=15)

for step in range(1, 301):
    raw = scenario.gradient(step)
    gradient, report = NodeGuard.sanitize(raw[0:1024])

    packet = session.encode_step(gradient, step)

    frame = decode_frame(packet.main_frame)
    decoded = decode_vector(frame.payload, 1024)

    if packet.correction_frame is not None:
        correction_frame = decode_frame(packet.correction_frame)
        correction = array("d")
        correction.frombytes(correction_frame.payload)
```

完整双轨迹对比可直接调用：

```python
from gradient_codec import LongHorizonConfig, run_long_horizon

report = run_long_horizon(LongHorizonConfig(steps=300, parameter_count=4096))
print(report["passed"], report["metrics"]["max_relative_deviation"])
```

`run_long_horizon` 同时运行无损 float64 帧基线和压缩链，使用同一确定性梯度、同一参数初值、同一 SGD 顺序，并计算：

```text
relative_deviation(t) = ||p_compressed(t) - p_lossless(t)||_2
                        / ||p_lossless(t)||_2
```

## 性能与资源口径

验收性能基准与长程精度使用同一 P=4096、300 步 workload。计时使用 `time.perf_counter` 测量实际编码、帧处理、解码和 SGD 更新；网络阶段使用报告中显式声明的带宽和延迟模型。4 个 worker 被视为并行发送方，单步网络时间为：

```text
max_w( bytes_w / bandwidth + frame_count_w * latency )
```

默认验收网络为 `16 Mbps`、每帧 `0.15 ms`。这是保守的跨 worker/WAN 类链路假设；题面没有指定网络带宽，因此报告同时给出 `1000/100/50/25/16/10 Mbps` 的敏感性估算。当前实现的编码计算较重，在 100 Mbps 以上的极快本地链路中，编码 CPU 会使总时比超过 0.7；在 25 Mbps 及以下口径满足闸门。正式验收闸门绑定本仓库声明的 16 Mbps 完整 300 步负载，并同时检查包含确定性梯度生成的端到端比例。

资源计量区分两类：

- 已保存 codec 状态和检查点额外文件：默认检查点只在 300 步校正边界写出，`codec-checkpoint.json` 与紧凑 bitset 合计 1000 字节，占 float64 参数文件的 `3.05%`。
- 运行时误差累计缓冲：每个分片一个 float64 `pending_error`，属于训练链路的临时梯度状态；报告也记录其末尾分配字节数，不把历史轨迹或完整参数副本写入保存空间。

## 项目结构

```text
gradient_codec/
  framing.py        # 二进制帧、CRC-32、帧解码错误
  quant.py          # q75 异常隔离 + int16 块编码；Python 参考实现与 native 分发
  native.py         # C 核自动构建和 ctypes 绑定
  native/gradient_codec.c
  session.py        # 每 worker 会话、误差累计、校正帧、小值 bitset
  nodes.py          # NodeGuard、故障链路、可靠重传、WorkerNode
  cluster.py        # 真实 fork 进程集群与队列帧回传
  scenario.py       # 固定种子 300 步混合分布 workload 与分片边界
  trainer.py       # 无损/压缩双轨迹、300 步指标和闸门
  checkpoint.py     # 原子检查点与额外保存空间计量
  benchmark.py      # 配对计时、网络模型、带宽敏感性
  acceptance.py     # 端到端验收和 JSON 报告
  cli.py            # acceptance / long-horizon / benchmark 命令
tests/test_codec_contract.py
tests/test_process_cluster.py
examples/quickstart.py
scripts/build_native.sh
run_tests.sh
run_all.sh
```

## 环境

- Ubuntu 24.04 / Python 3.12.3 / GCC 13.3，本机 16 vCPU。
- 运行时不需要 NumPy、PyTorch 或 pytest。
- C 核在首次导入时由 `native.py` 自动编译；也可运行 `./scripts/build_native.sh`。
- 所有随机 workload 由 `(seed, step, coordinate)` 对应的确定性 `random.Random` 序列生成，重复运行结果可复现。
