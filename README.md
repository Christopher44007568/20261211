# qat-perchannel — 逐通道量化感知训练组件

本仓库从零实现了一个可直接用于 PyTorch 训练的逐通道量化感知训练（QAT）组件。
它支持对称 int8 逐输出通道缩放、直通估计（STE）反向梯度、精确零尺度、任意样本
分片的确定性梯度归约、原子检查点与尺度指纹审计，并提供奇数通道/元素尾块回归、
性能和内存门禁。

当前交付环境为 Ubuntu 24.04、Python 3.12、PyTorch 2.15.0+CPU、16 逻辑 CPU，
没有可见 NVIDIA GPU。仓库代码同时支持 CUDA；CUDA 环境下基准自动改用
`torch.cuda.max_memory_allocated()` 测量显存峰值。本机的内存门禁使用独立进程
`/proc/self/status` 的 `VmHWM` 峰值 RSS，并同时报告原始 RSS 比例和扣除 Torch
运行时基线后的工作负载比例。

## 一键验证

```bash
bash scripts/run_checks.sh
```

该脚本会复用本机已有 PyTorch，构建可选 C++/CPU 融合内核，运行 28 个 pytest
用例、分片/续训契约检查和正式性能内存门禁。也可以直接运行：

```bash
python3 run_all_tests.py
python3 acceptance.py
python3 -m qat_perchannel.benchmark --check \
  --json-out artifacts/benchmark-report.json
```

若在隔离 `HOME` 中直接调用系统 Python 且找不到 pytest/PyTorch，可使用仓库脚本，
或显式加入本机站点包路径：

```bash
export PYTHONPATH="$PWD:/home/hj/.local/lib/python3.12/site-packages"
python3 -m pytest tests -q
```

最新一次完整验收结果写入：

- [artifacts/run-all-report.json](artifacts/run-all-report.json)
- [artifacts/contract-report.json](artifacts/contract-report.json)
- [artifacts/benchmark-report.json](artifacts/benchmark-report.json)
- [artifacts/pytest-junit.xml](artifacts/pytest-junit.xml)

## 需求与证据

| 题面要求 | 实现与验证 | 最新证据 |
| --- | --- | --- |
| 逐通道缩放 | `QuantSpec(channel_dim=0)`，尺度形状为 `[C_out]`；线性层权重为 `[C_out, C_in]`，卷积权重为 `[C_out,C_in,kH,kW]`，按除通道外的所有维度求 absmax。 | `tests/test_quantization_core.py` 覆盖 7 组奇数 `C/K/block`、多维卷积和 `channel_dim=1`。 |
| 反向梯度 | 自定义 `PerChannelQuantizeFunction`。权重梯度按 STE 原样回传；尺度梯度为 `Σ(grad_dequant * q)`，整数码在反向中视为固定网格坐标。 | `tests/test_autograd_gradients.py` 验证权重梯度与上游完全相等、尺度梯度对 float64 高精度 Oracle 的误差小于 `1e-6`。 |
| 零尺度参数 | 零尺度通道生成全零 int8 码和全零反量化结果；不做除零、不插入 epsilon、不借用其他通道尺度；该通道尺度梯度严格为 0。 | `test_zero_scale_channel_is_exact_zero_and_does_not_poison_neighbors` 等通过。 |
| 断点续训 | `save_checkpoint()` 原子写模型、优化器状态、步数、样本游标、Python/Torch/NumPy RNG 和每个尺度的 SHA-256 指纹；`load_checkpoint()` 先审计指纹再恢复。 | 6 步不间断训练与“4 步保存—恢复—2 步”的参数和损失最大差均为 `0.0`。 |
| 任意样本分片一致 | `partition_sample_indices()` 支持均衡连续、显式不均分片、空分片、轮询、随机连续和任意 assignment；`run_partition_equivalence()` 对照单机全批执行。严格 float32 模式按全局样本编号规范聚合；`distributed_runner.py` 提供真实 gloo 多进程 all-reduce。 | 逻辑契约 float64 批量最大梯度差 `3.64e-12`、float32 规范聚合 `0.0`；真实 2/3 进程分别为 `2.27e-13`/`4.55e-13`；量化码差异为 `0`。 |
| 奇数尾块不错用尺度 | PyTorch 分块后端和 C++ 内核都使用绝对通道区间 `[begin,end)`，最后一块用 `min` 截断；元素维也有显式 tile 尾块。 | `C=1/3/7/31/97`、`K=1/13/65/257`、`block=1/2/3/5/7/13` 对拍通过；显式构造第 7 通道尾块验证使用 `scale[6]`。 |
| 吞吐 ≥ FP32 路径 1.25× | 参考路径是多段 FP32 eager 量化+STE 反向；优化路径是分块 PyTorch 或融合 C++ 内核，写入紧凑 int8 码并融合尺度归约。基准交错配对、15 轮中位数。 | `4096×4096` 负载：参考中位 `120.017 ms`，优化中位 `62.738 ms`，加速 `1.913×`，门禁 `>=1.25` PASS。 |
| 显存/内存 ≤ FP32 路径 70% | CUDA 使用 `torch.cuda.max_memory_allocated()`；CPU 使用独立 worker 的 `VmHWM`。优化路径保存 int8 码并避免多趟 FP32 临时量化张量。 | CPU 峰值 RSS 参考 `726.36 MB`、优化 `484.90 MB`，原始比例 `0.668`；扣除空闲 Torch 基线后的比例 `0.522`，两项均 ≤ `0.70`。 |
| 允许尺度检查 | 尺度必须有限且非负、形状必须匹配；非法尺度显式抛出 `ValueError`，原生 ABI 也返回错误码。 | 非有限、负尺度和错误形状测试通过。 |
| 禁止截断小梯度 | STE 不做阈值、clip 或幅度过滤；`1e-20`、`1e-30` 级上游梯度仍原样到达权重。 | `test_straight_through_weight_gradient...` 和 `test_large_and_tiny_gradients...` 通过。 |
| 禁止跳过异常张量 | 不删除/跳过样本或张量；非法尺度直接失败，NaN/Inf 权重会按数值传播并在训练结果中暴露，而不是被静默替换。 | 代码中没有异常吞掉或跳过路径。 |
| 禁止额外存储掩盖收益 | 额外持久状态只有必要的 int8 量化码、尺度和检查点；基准不缓存完整历史张量，内存比例按实际峰值测量。 | 内存报告与测试存储核算一致。 |
| 恢复后尺度漂移作废 | 检查点保存尺度原始字节指纹；篡改任一尺度后 `audit_checkpoint()` 返回失败，`scale_drift_void_report()` 标记 `metrics_valid=false`、`all_metrics_void=true`，`load_checkpoint()` 抛出 `ScaleDriftError`。 | `test_scale_drift_is_detected_and_metrics_are_void` 和契约检查通过。 |

## 量化语义

默认配置为有符号对称 8-bit 量化：

```text
qmax = 2^(8-1) - 1 = 127
qmin = -127
scale[c] = max(abs(w[c, ...])) / 127
q[c, ...] = clamp(round_even(w[c, ...] / scale[c]), -127, 127)
w_q[c, ...] = q[c, ...] * scale[c]
```

使用 `[-127, 127]` 而不是 `[-128, 127]`，因此零点精确可表示。舍入默认与
PyTorch `torch.round` 一致，即半数取偶；也可显式选择 `half_away`。

训练时量化节点的反向为：

```text
∂L/∂w = ∂L/∂w_q                 # STE，原样回传
∂L/∂scale[c] = Σ_{j} ∂L/∂w_q[c,j] · q[c,j]
```

当 `scale[c] == 0` 时，前向码和反量化值均为 0，尺度梯度也为 0。尺度可以是
`nn.Parameter`，因此优化器会更新逐通道尺度；`PerChannelQuantizer` 默认对原始
尺度参数应用 `clamp_min(0)`，保证量化网格非负，同时 `clamp` 的反向仍会把梯度
传回原始参数。

## 快速使用

### 直接量化一个权重

```python
import torch
from qat_perchannel import QuantSpec, quantize_per_channel

weight = torch.randn(128, 512)
scale = weight.abs().amax(dim=1) / 127.0

result = quantize_per_channel(
    weight,
    scale,
    QuantSpec(bits=8, channel_dim=0),
    backend="auto",          # 有编译好的原生内核时使用 native，否则 blocked PyTorch
    channel_block=33,       # 故意使用奇数块，最后一块仍按绝对通道索引
)

print(result.quantized.shape, result.dequantized.shape, result.backend)
```

### 在训练模块中使用

```python
import torch
from qat_perchannel import QuantizedLinear

model = torch.nn.Sequential(
    QuantizedLinear(32, 64),
    torch.nn.ReLU(),
    QuantizedLinear(64, 4),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

x = torch.randn(16, 32)
y = torch.randn(16, 4)

loss = torch.nn.functional.mse_loss(model(x), y)
loss.backward()
optimizer.step()
```

`QuantizedLinear` 保持 `weight` 和可选 `bias` 的标准参数名，尺度位于
`quantizer.scale`。另有 `QuantizedConv2d` 和小型 `QATMLP` 可直接用于卷积和
检查点演示。

### 多分片等价验证

```python
from qat_perchannel import partition_sample_indices, run_partition_equivalence

partitions = [
    partition_sample_indices(100, units=1),
    partition_sample_indices(100, units=4),
    partition_sample_indices(100, sizes=[0, 17, 31, 52]),
    partition_sample_indices(100, units=5, strategy="round_robin"),
]

report = run_partition_equivalence(
    model, x, y, partitions,
    accumulation_dtype=torch.float64,
)
assert report["passed"]
```

对 float32 严格逐样本规范聚合，可使用
`gradient_mode="sample_canonical"`。该模式按全局样本编号排序各执行单元的梯度
贡献，因此样本分配给哪个单元不会改变聚合顺序。真实 `torch.distributed` 环境可
使用 `TorchDistributedGradientAggregator` 对参数梯度执行阻塞 SUM all-reduce。

仓库还提供可直接启动的 gloo 多进程演示：

```bash
PYTHONPATH="$PWD:/home/hj/.local/lib/python3.12/site-packages" \
  python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m qat_perchannel.distributed_runner
```

本机已验证 2 进程等分 `[8,8]` 的最大梯度差为 `2.27e-13`，3 进程奇数尾片
`[6,5,5]` 的最大梯度差为 `4.55e-13`，均远小于 `1e-6`。

### 检查点与尺度漂移审计

```python
from qat_perchannel import save_checkpoint, load_checkpoint, audit_checkpoint

save_checkpoint(
    "artifacts/qat-checkpoint.pt",
    model,
    optimizer,
    step=10,
    cursor=10 * batch_size,
    config={"model": "QATMLP", "lr": 0.01},
)

state = load_checkpoint("artifacts/qat-checkpoint.pt", model, optimizer)
# 若文件中的 scale 与保存时指纹不一致，会抛出 ScaleDriftError。

audit = audit_checkpoint("artifacts/qat-checkpoint.pt")
if not audit.ok:
    # scale_drift_void_report(audit) 会给出 all_metrics_void=True。
    ...
```

检查点同时写出 `.json` 清单，包含格式版本、步数、配置和每个尺度的指纹、形状、
dtype。临时文件通过 `os.replace` 原子替换，避免恢复到半写文件。

## 目录结构

```text
qat_perchannel/
  quantization.py      # QuantSpec、规范量化、STE autograd、尺度梯度
  modules.py           # PerChannelQuantizer、QuantizedLinear/Conv2d、QATMLP
  distributed.py       # 样本分片、逻辑执行单元、规范归约、等价报告、DDP 适配器
  checkpoint.py        # 原子检查点、尺度指纹、恢复和漂移审计
  benchmark.py         # 交错配对吞吐与 CPU/CUDA 内存门禁
  acceptance.py        # 分片/续训端到端契约
  native_kernel.py     # C++ 内核 ctypes 绑定
  build_native.py      # 从 native/qat_kernel.cpp 构建 .so
native/qat_kernel.cpp  # 无 Python 头依赖的融合 CPU 内核
tests/                 # 28 个 pytest 回归用例
benchmarks/            # 命令行基准包装
scripts/               # 构建和一键检查脚本
run_all_tests.py       # 测试 + 契约 + 基准的总入口
acceptance.py          # 面向验收的薄入口
artifacts/             # JSON/JUnit/日志证据
```

## 性能与内存口径

基准固定处理一个 `4096 × 4096` 的 FP32 权重矩阵，即 16,777,216 个通道元素，
每通道一个尺度。参考路径是等价的未融合 PyTorch FP32 多段 eager 实现；优化路径
优先调用编译后的 C++ 融合内核，否则使用分块 PyTorch。两侧使用相同舍入规则、
相同整数范围和相同 STE 反向语义。计时包含一次 QAT 前向和尺度/权重反向节点，
不包含一次性数据构造。

速度使用交错轮次的中位数比值，门禁为 `speedup_median >= 1.25`。CPU 内存由三个
独立 worker 分别测量空闲 Torch、参考路径和优化路径的 `VmHWM`，同时要求原始
峰值 RSS 比和工作负载归因 RSS 比均不超过 `0.70`。在有其他并发任务的共享主机
上重复运行时，绝对毫秒会波动，但本仓库的固定种子正确性和脚本内硬门禁不依赖
固定机器速度。

## 已知环境边界

- 本容器没有 NVIDIA GPU，因此 `artifacts/benchmark-report.json` 的性能/内存数字
  是 CPU 结果。CUDA 代码路径和 `torch.cuda.max_memory_allocated()` 测量已实现，
  但未在本机 GPU 上执行。
- 可选 C++ 内核仅加速 CPU float32、`channel_dim=0`、8-bit 连续权重。其他
  dtype、通道维或 CUDA 张量自动使用等价的分块 PyTorch 后端。
- 真实多进程 `torch.distributed` 适配器已提供；本仓库的自动化数值契约主要通过
  同进程逻辑执行单元和规范样本聚合锁定分片不变性，避免在共享容器中引入不稳定的
  多进程测试。
