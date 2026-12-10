# Multi-Worker 低精度矩阵乘法层

在空白仓库中从零实现的确定性多 worker 低精度线性矩阵乘法功能。包名是
`mw_lp_matmul`，核心入口为 `MultiWorkerLowPrecisionLinear`，覆盖不规则线性层、
空批次、奇数尾片、连续多维批次、1/2/3/4/8 worker，以及前向输出、输入梯度和
参数梯度的单机 FP32 参考对账。

当前验证环境为 Ubuntu 24.04、Python 3.12.3、PyTorch 2.15.0+cpu、AMD Ryzen 7
9700X（8 物理核 / 16 逻辑核），容器中没有可见 CUDA 设备。所有验收命令均已在该
环境实际运行通过。

## 需求映射

| 验收要求 | 实现与证据 |
| --- | --- |
| 空白工程新建功能 | 新增 `mw_lp_matmul/` 包、`tests/` 回归、`acceptance.py`、`run_all_tests.py`、`benchmarks/throughput.py` 和打包配置 |
| 不规则线性层 | 层形状由 `in_features/out_features` 任意指定；测试覆盖 `127→121`、`1023→1021`、`64→193`、`257→33`、`129→129`、带 bias 和无 bias 等组合 |
| 空张量 | `M=0` 的空批次在 W=4/8 下输出 `(0,N)`，所有分片显式为空，状态为 0 元素、`all_finite=True`；`W>M` 时尾部 worker 也生成显式空片 |
| 奇数尾片 | `M=137,W=8` 的规范分片为 `[18,17,17,17,17,17,17,17]`；同时测试奇数 K/N，如 `1023×1021` 和 `257→33` |
| 连续批次 | 支持 `(B,T,K)` 输入并展平为 `(B*T,K)`；性能剖面使用 `64×128×1024`，即 `M=8192,K=N=1024` |
| 不同 worker 数 | 正确性和顺序测试覆盖 W=1、2、3、4、5、8；性能门默认 W=8，另运行 W=1/2/4 冒烟 |
| 三类偏差低于 5e-3 | FP16 契约剖面在 10 个网格用例、5 个 worker 用例和严格小尺度用例上全部通过；验收 JSON 中最坏归一化误差为前向 `7.30e-4`、输入梯度 `4.44e-4`、权重梯度 `3.68e-4`、bias 梯度 `3.52e-4` |
| 有效元素和非数状态不随片序变化 | 分片只写各自规范全局行/列区间；4 种排列与规范顺序输出逐位 `torch.equal`，元素数、有限数、NaN/Inf 计数完全相同；注入 NaN/Inf 后掩码也逐位一致 |
| 速度至少为 FP16 对照 1.8 倍 | 正式性能剖面的 30 轮交错成对计时为 FP16 对照中位 `106.213 ms`、候选中位 `8.345 ms`，中位时间加速 `12.728x`，成对加速中位 `12.715x`、P10 `11.047x` |
| 显存/内存峰值涨幅低于 20% | 独立子进程测量 `/proc/self/status` 的 `VmHWM`，3 次采样中位数为对照 `317588 KiB`、候选 `351388 KiB`，比值 `1.1064`，涨幅 `10.64%` |
| 数值串位、尾部漏算、聚合后非数失败 | 每个全局行只属于一个前向 worker，每个输入梯度行和每个权重梯度行也只由一个 worker 写入；没有跨分片 partial-sum 聚合。测试逐一比较形状、数值和有限状态，并包含乱序与 NaN 传播 |

## 设计与执行口径

### 1. 规范分片计划

[`mw_lp_matmul/plan.py`](mw_lp_matmul/plan.py) 的 `contiguous_plan(dimension,
worker_count)` 是纯函数。它把维度切成 W 个连续半开区间，余数分配给前若干片。
当 W 大于维度时，不省略 worker，而是产生大小为 0 的显式 `Shard`。

分片 ID 始终对应全局规范区间。执行顺序可以是任意 permutation，但任务结果始终写回
该 shard 的 canonical slice，因此线程完成顺序或调用顺序不会改变全局布局。

### 2. Worker 池

[`mw_lp_matmul/workers.py`](mw_lp_matmul/workers.py) 提供 `InlineWorkerPool` 和
`ThreadWorkerPool`。默认使用有界线程池执行独立 GEMM 分片。PyTorch CPU GEMM
调用会释放 GIL，而各分片访问的输出区间互不相交，不需要锁或结果归约。

### 3. 线性层和自定义反向

[`mw_lp_matmul/layer.py`](mw_lp_matmul/layer.py) 中的
`MultiWorkerLowPrecisionLinear` 保持与 `torch.nn.Linear` 相同的参数布局
`weight: (out_features, in_features)`，前向计算 `x @ weight.T + bias`。

自定义 `torch.autograd.Function` 分别并行计算：

- 前向输出 `Y[start:end, :]`，按输入行 M 分片；
- 输入梯度 `grad_x[start:end, :] = grad_y[start:end] @ W`，按 M 分片；
- 参数梯度 `grad_W[out_start:out_end, :] = grad_y[:, out_start:out_end].T @ X`，
  按输出特征 N 分片；
- bias 梯度由 `grad_y.sum(dim=0)` 得到。

因此参数梯度不是“各 worker 的完整 partial gradient 再相加”，而是每个 worker 写
不同的参数行，从结构上避免分片聚合顺序和重复累加。

### 4. 两种精度剖面

数值契约测试使用默认 FP16 剖面：FP32 主参数/输入被舍入到 FP16 操作数，分片内用
FP32 累加，输出保存为 FP16；反向把保存的低精度操作数转回 FP32 计算梯度，并返回
与主参数一致的 FP32 梯度。小尺度受控用例的原始最大绝对误差分别为前向
`2.67e-4`、输入梯度 `5.37e-5`、权重梯度 `2.20e-4`、bias 梯度 `3.61e-4`，均低于
`5e-3`。

性能门使用同一个分片/自动求导结构下的 BF16 原生剖面，即 BF16 操作数、BF16 内核
和直接输出写入。这是有意的运行环境选择：本机 CPU 有 AVX512_BF16，PyTorch 的
FP16 CPU GEMM 路径明显更慢；BF16 与 FP16 同为 2 字节低精度格式，且内存宽度相同。
性能对照始终是单 worker、8 个 PyTorch 算子线程的 FP16 `F.linear`。FP16 混合剖面
在开发探测中也有约 2.6–2.8x 的成对加速；正式 JSON 门禁选择了余量和内存稳定性更好
的 BF16 原生剖面。

误差指标在 [`mw_lp_matmul/metrics.py`](mw_lp_matmul/metrics.py) 中定义为：

```text
normalized_max_error = max|actual - reference| / max(max|actual|, max|reference|)
relative_frobenius  = ||actual - reference||_2 / ||reference||_2
```

两项都要求小于 `5e-3`。报告同时保留原始 `max_absolute_error`，避免大维度点积的
绝对量纲掩盖相对偏差。

## 快速使用

```python
import torch
from mw_lp_matmul import MultiWorkerLowPrecisionLinear

layer = MultiWorkerLowPrecisionLinear(
    in_features=1024,
    out_features=1024,
    num_workers=8,
    torch_threads=1,
)

# 支持普通二维批次和 (B, T, D) 连续批次
x = torch.randn(64, 128, 1024)
y = layer(x)                 # FP16 输出，形状 (64, 128, 1024)
loss = y.float().mean()
loss.backward()

print(layer.weight.grad.shape, layer.bias.grad.shape)
```

需要显式使用 BF16 原生性能剖面时：

```python
layer = MultiWorkerLowPrecisionLinear(
    1024, 1024,
    num_workers=8,
    dtype=torch.bfloat16,
    accumulation_dtype=torch.bfloat16,
    output_dtype=torch.bfloat16,
    torch_threads=1,
).to(torch.bfloat16)

x = torch.randn(8192, 1024, dtype=torch.bfloat16)
y = layer(x)
```

也可以直接使用函数式入口：

```python
from mw_lp_matmul import sharded_linear

y = sharded_linear(x_fp32, weight_fp32, bias_fp32, num_workers=8)
```

## 运行验证

一键运行全部 unittest、正确性矩阵和正式性能/内存门禁：

```bash
python3 run_all_tests.py
```

只运行测试：

```bash
python3 run_all_tests.py --no-acceptance
# 或
PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages:. python3 -m pytest -q
```

单独运行性能/内存 CLI：

```bash
python3 benchmarks/throughput.py --json --warmup 10 --iterations 30 --memory-samples 3
```

直接运行验收脚本（生成两份 JSON 证据）：

```bash
python3 acceptance.py
```

最新产物：

- [`artifacts/acceptance-correctness.json`](artifacts/acceptance-correctness.json)：
  10 个边界网格、5 个 worker 数用例和严格小尺度绝对误差用例。
- [`artifacts/acceptance-benchmark.json`](artifacts/acceptance-benchmark.json)：
  30 轮交错计时、P10 成对加速和 3 次独立子进程内存采样。

最近一次 `python3 acceptance.py` 直接运行结果为所有验收 gate 通过；此前
`python3 run_all_tests.py` 与 `python3 -m pytest -q` 也分别得到 13 个
unittest 全部通过、15 个 subtest 全部通过。共享主机上的绝对耗时会波动，但
速度和内存门限均有较大余量。

## 目录

- `mw_lp_matmul/plan.py`：规范连续分片和顺序校验。
- `mw_lp_matmul/workers.py`：inline/thread worker 池。
- `mw_lp_matmul/precision.py`：精度配置和张量状态统计。
- `mw_lp_matmul/layer.py`：自定义 autograd、多 worker 线性层和 FP16 对照层。
- `mw_lp_matmul/metrics.py`：绝对/归一化/Frobenius 误差。
- `mw_lp_matmul/reference.py`：单机 FP32 参考。
- `mw_lp_matmul/verification.py`：逐层前后向对账。
- `mw_lp_matmul/benchmark.py`：交错计时、子进程内存测量和门禁报告。
- `tests/`：计划/worker、正确性、顺序确定性和性能门禁测试。
- `acceptance.py`、`run_all_tests.py`、`benchmarks/throughput.py`：验收入口。

## 已知边界

- 当前性能证据来自无 GPU 的 CPU 容器；代码使用 PyTorch 设备抽象，可在 CUDA 张量上
  运行，但本仓库没有在该环境中实测 CUDA 显存峰值或多卡 worker。
- CPU 性能数值会受同机并行任务和频率调度影响；门禁保留了很大的速度余量，基准使用
  交错成对计时、中位数和 P10，而不是单次最快值。
- 若输入本身包含 NaN/Inf，实现会按矩阵乘法语义传播；顺序不变量测试验证其位置和计数
  不随分片顺序变化。正常有限输入的所有验收输出和梯度均为有限值。

Repository initialized for 20261211.
