# 分布式训练中间张量传导交付包

本工程在空仓库内实现了一个可运行、可测试、可验收的中间张量传导协议。它覆盖 2 到 8 个参与节点、空张量、连续批次、断线重连、ACK 丢失重试和极端浮点幅值，并同时校验目标张量、反向导数、训练损失、压缩负载、吞吐和恢复记录。

## 验收结果

最近一次 `./run_checks.sh` 生成的机器可读报告位于 [acceptance-report.json](/home/hj/userfeedback2/uid5-0011/artifacts/acceptance-report.json)，恢复账本位于 [recovery-ledger.jsonl](/home/hj/userfeedback2/uid5-0011/artifacts/recovery-ledger.jsonl)，测试日志位于 [unit-test.log](/home/hj/userfeedback2/uid5-0011/artifacts/unit-test.log)。

| 要求 | 实现方式 | 本次实测 | 门限 |
| --- | --- | --- | --- |
| 2 到 8 节点 | 每种节点数运行分段 CNN 训练对照和恢复矩阵 | 7 个规模全部 PASS | 2 ≤ N ≤ 8 |
| 张量、导数、损失对照 | 无损编解码 + PyTorch 分段前向/反向 | 数值矩阵最大相对差异 `0.0` | `< 1e-6` |
| 空局部张量 | 显式保留 shape 和零元素段 | `(0,16,8,8)` 等位级往返通过 | 不丢失 shape |
| 极端幅值 | 覆盖 `±1e30`、`±1e-30`、float32 tiny、Inf、NaN | IEEE 位级一致，损失/梯度相对误差 `0.0` | `< 1e-6` |
| 连续批次与断线重连 | 稳定 `message_id`、追加式账本、故障链路 | 140 条唯一记录，7 次 ACK 重试，重载仍为 140 条 | 不重复计入 |
| 有效载荷削减 | 稀疏掩码 + 精确 float32 段 + zstd/zlib | 真实 CNN 激活总体削减 `74.87%`，最坏单消息削减 `74.51%` | `≥ 55%` |
| 单位时间完成量 | 同一负载交替计时，链路按字节速率 pacing，计时含编解码 | 压缩路径中位 `0.2175s`，原始路径 `0.5312s`，加速 `2.442x` | `≥ 1.2x` |
| 保留临时记录 | JSONL 恢复账本和记录字节核算 | 最大节点记录占中间张量体积 `4.09%` | `< 15%` |

报告中的吞吐基准使用 8 个 `(16,64,32,32)` 的 dropout 形态确定性激活，链路速率为 `64,000,000 bytes/s`（约 512 Mbps），延迟 `20 µs`，重复 3 次并取中位数。压缩计时包含 zstd 编码、解码和链路 pacing；原始路径包含原始字节生成、重建和同样的 pacing。

## 快速复现

在当前容器中可直接运行：

```bash
./run_checks.sh
```

脚本会自动把本机已有的 NumPy/PyTorch 站点目录加入 `PYTHONPATH`，然后运行 13 个 unittest 和完整验收。预期最后输出：

```text
Ran 13 tests ... OK
ACCEPTANCE GATES
  numeric: PASS
  payload: PASS
  throughput: PASS
  recovery_records: PASS
  all: PASS
FINAL ACCEPTANCE: {"numeric": true, "payload": true, "recovery_records": true, "throughput": true}
```

标准 Python 环境也可以安装依赖后运行：

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 -m tensor_relay.acceptance
python3 benchmarks/bench_throughput.py
```

当前执行会话的 `HOME` 被隔离到 relay 目录，默认 `python3` 看不到 `/home/hj/.local/lib/python3.12/site-packages` 中的 NumPy/PyTorch。`run_checks.sh` 已处理该环境差异；手动运行时可使用：

```bash
HOME=/home/hj PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages:. \
  python3 -m unittest discover -s tests -v
```

## 工程结构

```text
tensor_relay/
  codec.py          # 版本化 float32 无损编解码、稀疏掩码、zlib/zstd 格式
  compression.py    # 可选 libzstd ctypes 后端，缺失时回退 zlib
  protocol.py       # TensorFrame、message_id 和传输异常
  recovery.py       # 追加式 RecoveryLedger、幂等 Receiver、JSONL 重载
  transport.py      # 断线/ACK 丢失故障链路和 alpha-beta PacedLink
  metrics.py        # 元素相对误差、缩放最大绝对误差、相对 L2
  training.py       # 2..8 节点分段 CNN、损失/梯度对照、压缩负载矩阵
  benchmark.py       # 原始链路与压缩链路吞吐基准
  acceptance.py     # 全量验收编排并写 JSON 报告
tests/              # codec、恢复、训练对照、基准回归测试
benchmarks/         # 基准命令入口
scripts/            # 验收命令入口
artifacts/          # 报告、账本和运行日志
```

## 协议设计

### 无损张量编码

中间张量声明为小端 float32。默认 `sparse-zstd` 格式包含显式头、shape、各段长度、IEEE 零字掩码和压缩后的非零 float32 字节。正零通过掩码省略，负零、subnormal、Inf 和 NaN 的原始位仍保存在值段中，因此解码是位级往返。

当系统没有 `libzstd.so.1` 时，编解码器自动使用标准库 zlib 的 `sparse-zlib` 配置。`auto` profile 还会比较稀疏 zstd、稀疏 zlib、原始 zlib 和未压缩表示，选择最小完整载荷。载荷字节数包含协议头和压缩段，不只统计压缩数据。

选择无损路径是满足 `1e-6` 数值门的关键。量化压缩虽然可能进一步减小体积，但 ReLU 边界附近的微小输入扰动可能放大某些梯度元素的相对差异；本交付没有用放松梯度容差或事后修正来掩盖该问题。

### 断线恢复和 exactly-once

每个逻辑传输使用稳定 ID：

```text
{session_id}:batch-{batch_id:04d}:boundary-{boundary_id:02d}
```

帧重试只增加 `attempt`，不改变 `message_id`。接收端首次处理时把记录追加到 `RecoveryLedger`；重复帧返回缓存张量和已有记录，并单独记录 duplicate event。断线发生在接收前时，帧不会提交，重连后用同一逻辑消息发送。ACK 丢失发生在接收提交后时，重试会命中幂等路径，因此账本记录数等于“节点数 × 批次数 × 链路数”。

验收矩阵对每个 `N=2..8` 运行 5 个批次和 `N-1` 条链路，共提交 `5 × Σ(N-1) = 140` 条唯一记录。每个节点规模注入一次断线重连和一次 ACK 丢失重试，因此有 7 次 duplicate event。账本写入 JSONL 后重新加载，记录数仍为 140。

### 训练数值对照

`training.PipelineCNN` 把一个 `Conv2d → BatchNorm2d → ReLU` 块分配给每个节点，形成 2 到 8 段流水线。参考路径在同一模型上直接前向并计算交叉熵损失和每个边界激活的梯度。

压缩路径对每个边界执行真实编码和解码，然后把解码张量作为接收端叶子输入，运行该边界之后的所有 stage 和分类头，再反向计算目标端导数。验收同时检查：

- 接收张量与发送端原始 float32 的位一致性和相对误差；
- 替换边界后下游损失与参考损失的相对差异；
- 接收端梯度与参考梯度的元素相对误差、按最大梯度归一化的最大绝对误差和相对 L2；
- 所有边界依次经过编解码的完整流水线损失。

极端幅值检查使用稳定的小权重线性 MSE 路径，避免 `1e30` 输入在普通卷积平方路径中溢出，同时仍验证大尺度、小尺度和特殊 IEEE 值下的损失与导数。

### 性能与记录预算

吞吐基准在同一进程内移动真实编码字节，并使用 `PacedLink` 按 `nbytes / bandwidth + latency` 累计并睡眠，模拟受限链路的传输时间。压缩路径的计时包含编码、解码和 pacing；基准的位级往返校验在计时外单独执行。

恢复记录大小按每条 JSONL 记录的 UTF-8 字节加换行计算。验收中的最大比例为 `10,710 / 262,144 = 4.09%`，低于 15%。Codec 的瞬时数组和压缩缓冲区属于可释放的编码工作内存，不是需要保留的恢复记录；恢复协议只保留账本、消息身份、校验和和必要的接收缓存。

## 复现单个模块

```bash
python3 -m unittest tests.test_codec -v
python3 -m unittest tests.test_recovery -v
python3 -m unittest tests.test_training -v
python3 -m tensor_relay.acceptance
python3 -m tensor_relay.benchmark
```

程序入口也可直接调用：

```python
import numpy as np
from tensor_relay import encode_float32, decode_float32

tensor = np.random.default_rng(0).normal(size=(8, 32, 16, 16)).astype(np.float32)
payload = encode_float32(tensor, profile="sparse-zstd")
restored = decode_float32(payload)
assert np.array_equal(tensor.view(np.uint32), restored.view(np.uint32))
```

## 边界和实现说明

- 当前网络层是确定性的进程内链路模拟，包含真实字节复制、字节计数、带宽 pacing、断线状态和 ACK/帧丢失钩子。它适合在空工程中无外部依赖地复现和测试协议语义；`FaultInjectingLink` 的帧和账本接口可以替换为 TCP/gRPC 传输。
- 数值训练检查使用 CPU 版 PyTorch 2.15 和 NumPy 2.5；核心 codec 只要求 NumPy 和标准库，zstd 为可选系统库。
- 吞吐数字依赖机器负载、CPU、zstd 实现和声明的链路速率。`artifacts/acceptance-report.json` 保存每次运行的原始计时数组和完整分项，门限判断由代码执行而不是手写结论。
