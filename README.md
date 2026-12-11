# 复数 FFT 批处理内核

从零实现的单线程 C++17 复数 FFT 批处理内核，通过稳定 C ABI 和 Python 标准库 `ctypes` 暴露接口。运行时不依赖 NumPy、FFTW 或其他第三方包；NumPy 存在时会自动接受 `complex128` 一维/二维数组并返回同类型结果。

## 变换约定

使用标准正向 DFT：

```text
X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i*k*n/N)
```

输出始终按自然频率身份 `k = 0, 1, ..., N-1` 排列，不做 `fftshift`。最后一个元素就是 `k=N-1` 频率桶。空序列返回空复数结果，单点序列返回长度 1 的 `complex` 结果且 `k=0` 等于输入。

每个批次独立保存长度和频率身份。Python 层支持等长二维批次、行长度不同的 ragged batch，以及重复调用中长度变化的场景；原生层没有跨批次可变计划状态或全局频率表。

## 快速使用

```python
from complex_fft_batch import batch_fft

spectrum = batch_fft([1 + 0j, 0j, 0j, 0j])

# 等长或不等长批次都可以；每一行拥有自己的 N 和频率顺序
batches = [
    [1 + 0j, 0j, 0j, 0j],
    [complex(i, -i) for i in range(1023)],
]
spectra = batch_fft(batches)
```

NumPy 可用时：

```python
import numpy as np
from complex_fft_batch import batch_fft

x = np.random.default_rng(0).normal(size=(16, 1000)) + 1j * np.random.default_rng(1).normal(size=(16, 1000))
y = batch_fft(x)  # np.complex128, shape=(16, 1000)
```

输入序列只被读取。Python list 路径会转换为交错 `float64` 缓冲，NumPy 路径直接使用 `complex128` 的 `{real, imag}` 布局；输出写入独立缓冲。

## 构建与验收

```bash
make lib
python3 -m unittest discover -s tests -v
python3 acceptance.py

# 或一键执行
./run_all_tests.sh
```

单独运行基准和内存检查：

```bash
python3 bench/benchmark.py
python3 bench/memory_check.py
```

`acceptance.py` 会运行 20 个 unittest 方法、同口径性能基准和内存门禁，并写入：

- `artifacts/acceptance_report.json`
- `artifacts/benchmark.json`
- `artifacts/memory_report.json`

本机环境为 Ubuntu 24.04、g++ 13.3、AMD Ryzen 7 9700X。默认 `make lib` 使用 `-O3 -std=c++17`。默认隔离 Python 环境没有暴露真实用户站点中的 NumPy，直接运行验收时 `Ran 20 tests` 且 2 个 NumPy 适配用例跳过，其余 18 个用例通过。把 `/home/hj/.local/lib/python3.12/site-packages` 加入 `PYTHONPATH` 后，NumPy 2.5.5 可用，同一套 20 个测试全部通过，其中 `5 × 1023` 的 NumPy 二维批次与 `np.fft.fft` 对拍一致。

## 覆盖的边界和验证

| 题面要求 | 实现与验证 |
| --- | --- |
| 空序列、单点 | 显式处理 `N=0` 和 `N=1`；断言 Python `complex` 类型、长度和 `k=0` 顺序 |
| 非二次幂长度 | 覆盖 3 到 1009 的大量合数、素数和尾长，包括 1000、1023、997、1009 |
| 尾部频率 | 对每个长度构造 `k=N-1` 纯音，断言末桶接近 `N` 且其他桶不串入该身份 |
| 极高振幅 | 测试 `1e306`、`1e120/1e200` 量级；内核按批次有限最大振幅归一化后计算并恢复尺度，避免相干求和溢出 |
| 连续批次 | 测试 6 行 `N=1000`、20 次变化长度调用和 ragged 批次；分组结果与逐行独立结果一致 |
| 批次状态串扰 | 同一 `BatchFFT` 实例交替使用 `4, 8, 3, 16, 5, 32, 7, 64, 11, 1000`；原生 C ABI 的 segments 路径按 offsets 确定每段长度 |
| 非有限输入 | `NaN` 和 `±Inf` 不导致崩溃，按 IEEE 复数算术传播；含非有限值的行不会污染同批正常行，原输入保持不变 |
| 高精度偏差 | `tests/high_precision_reference.py` 使用 64/70 位 Decimal Taylor 三角函数作为 oracle；所有测试要求归一化频谱误差低于 `1e-7`，实际普通随机用例通常在 `1e-10` 或更优 |
| 原输入不变 | 测试保存调用前后的实部/虚部并逐值比较 |

## 算法和资源口径

- `N` 为二次幂时，先把输入缩放到输出缓冲，再执行原地迭代 radix-2 DIT，包含位反转和阶段旋转因子递推。该主路径不分配大型工作数组。
- 小长度直接使用 O(N²) DFT 作为基数块。
- 平滑合数使用自然顺序 Cooley-Tukey 分解，递归完成列变换、旋转因子和行变换，输出仍为自然频率顺序。
- 较长的非二次幂批次使用 Bluestein 转为长度 `L >= 2N-1` 的二次幂卷积。等长批处理只构造一次卷积核频谱，所有行复用该只读频谱和一个 padded work array。
- `cfb_estimated_scratch_bytes` 导出与实际选择一致的内核额外堆内存估算。内存门禁定义一个复数数组为 `B*N*16` 字节，要求内核临时资源低于 `2 * B*N*16`；输入和输出是调用方持有的两份数据，不计入内核 scratch 指标。

最近一次默认构建的同缓冲、同 C++ 语言基准结果如下。FFT 和朴素 DFT 都通过 `cfb_transform_batch` 与 `cfb_naive_batch` 操作相同交错缓冲，计时取 best-of。

| 工作负载 | FFT best | 朴素 DFT best | 加速比 |
| --- | ---: | ---: | ---: |
| 64 × 1024 | 0.608 ms | 119.268 ms | 196.24× |
| 32 × 1000（非二次幂门禁） | 1.962 ms | 56.827 ms | 28.96× |
| 16 × 2048 | 0.325 ms | 119.979 ms | 369.10× |
| 4 × 1023（尾长） | 0.268 ms | 7.419 ms | 27.71× |
| 8 × 4096 | 0.370 ms | 239.133 ms | 646.49× |

内存检查结果中，二次幂路径内核 scratch 为 0；32 × 1000 的 Bluestein scratch 为 64 KiB，相当于一个复数数组的 0.128 倍；4 × 1023 为 64 KiB，相当于一个复数数组的 1.001 倍，均低于两倍门禁。

## 目录

```text
cpp/fft_batch.h          C ABI 声明
cpp/fft_batch.cpp        FFT、Bluestein、朴素参考和内存估算实现
complex_fft_batch/       Python ctypes API 与可选 NumPy 适配
tests/                   unittest、Decimal 高精度参考和全部边界用例
bench/benchmark.py       同口径 20 倍性能门禁
bench/memory_check.py    两倍复数数组资源门禁
examples/demo.py         最小调用示例
acceptance.py            汇总测试、性能和内存验收
```
