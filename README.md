# huber-one

`huber-one` 是一个零第三方运行时依赖的一维加权 Huber 位置估计器。核心由 C++17 实现并通过稳定 C ABI 暴露，Python 包只用标准库 `ctypes` 调用，同时提供 CSV/TSV/JSON/JSONL 命令行、独立 Python 参考实现、单元测试、259 项验收和吞吐基准。

项目面向题面中的高离群比例、零尺度、分数权重、重复值、任意分片合并和固定摘要状态。估计过程不删除离群点，不把权重展开成整数样本数，也不使用固定常数尺度。

## 快速开始

```bash
bash build.sh
python3 examples/quickstart.py
python3 -m huber fit examples/shards/shard_a.csv \
  examples/shards/shard_b.csv examples/shards/shard_c.tsv \
  --format text
```

Python API 的最小调用如下。

```python
from huber import fit, fit_shards

result = fit(
    values=[0.0, 1.0, 2.0, 3.0, 100.0],
    weights=[1.0, 1.0, 1.0, 1.0, 0.2],
    tuning=1.345,
    confidence=0.95,
)

print(result.location)
print(result.scale)
print(result.objective_mean)
print(result.interval)

shards = [
    ([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]),
    ([3.0, 4.0, 100.0], [1.0, 1.0, 0.1]),
]
merged = fit_shards(shards)
```

C/C++ 调用方可以直接包含 [huber.h](include/huber.h) 并链接 `build/libhuber.so`。`HuberResult` 是固定布局 POD，包含中心、尺度、目标、标准误、区间、收敛轮数和状态标志。

## 数学口径

默认 Huber 调谐常数为 `k = 1.345`，在高斯样本下对应约 95% 效率。默认置信水平为 `0.95`。

对有限实数 `x_i` 和非负有限权重 `w_i`，先按值排序并合并完全相同的 `x`。合并时同时累加权重 `Σw_i` 和平方权重 `Σw_i²`。权重是目标函数中的乘性 case weight，不是整数重复次数。

加权中位数使用确定性边界规则。设总权重为 `W`，首个满足累计权重 `C_j >= W/2` 的值为候选。若 `C_j` 恰好在边界等于 `W/2` 且存在下一个不同值，则返回相邻两个值的中点。传入 `quantile_rule="lower"` 时始终返回左侧值。

尺度先由加权中位数中心 `μ0` 的加权 MAD 得到。

```text
MAD    = weighted_median(|x_i - μ0|, w_i)
scale  = MAD / Φ⁻¹(3/4)
       ≈ 1.482602218505602 × MAD
```

当 MAD 为正时，Huber 位置通过 IRLS 最小化固定尺度下的 Huber 目标。

```text
z_i     = (x_i - μ) / scale
ψ(z)    = clamp(z, -k, k)
a_i     = 1                         if |z_i| <= k
          k / |z_i|                  if |z_i| > k
μ_new   = Σ w_i a_i x_i / Σ w_i a_i
ρ_k(z)  = 0.5 z²                     if |z| <= k
          k|z| - 0.5 k²              if |z| > k
```

默认最多迭代 200 轮，相对收敛容差为 `1e-14`。C++ 热累积使用 `long double` 和 Kahan 求和，Python 独立参考使用普通 `float` 与 `math.fsum`。多轮迭代只用于求稳定不动点，不会截断或删除样本。

返回的目标同时给出原始加权和 `objective_sum = Σ w_i ρ(z_i)` 与按总权重归一化的 `objective_mean`。区间使用稳健三明治标准误。

```text
D       = Σ w_i ψ'(z_i)
M       = Σ w_i² ψ(z_i)²
SE(μ)   = scale × sqrt(M) / |D|
CI95    = μ ± Φ⁻¹(0.975) × SE(μ)
```

当所有值完全相同时，`scale = 0`、目标为 0、区间退化为该常数。若重复中心值携带至少一半权重导致 MAD 为零但数据并非常数，核心使用 `1e-12 × (max(x) - min(x))` 作为数值稳定尺度地板，并在结果中设置 `used_fallback_scale=true`。该分支保证后续 IRLS 可定义，同时使所有非中心差异进入 Huber 裁剪区。

仿射变换满足题目要求的不变量。整体平移 `x' = x + c` 时，`location' = location + c` 且 `scale' = scale`。尺度缩放 `x' = a x + c` 时，`location' = a location + c`，`scale' = |a| scale`。

## 分片合并

`fit_shards` 接受任意多个 `(values, weights)` 分片。C ABI 的 `huber_fit_shards` 接收分片指针、权重指针和长度数组，所有分片在同一个规范化加权多重集上排序和求解。

因此以下变化不会改变中心、尺度、目标和区间。

- 分片边界变化。
- 分片到达顺序或传入顺序变化。
- 片内记录顺序变化。
- 同一值在多个分片中重复出现。
- 不同分片使用不同表头或 CSV/TSV/JSON 格式。

CLI 可以直接传入多个文件，每个文件视为一个分片。CSV 默认识别 `x/value/y/measurement/location` 值列和 `w/weight/sample_weight` 权重列，也可以用 `--value-column` 与 `--weight-column` 指定列名或零基位置。

## 硬约束对应关系

| 题面约束 | 实现方式 | 验证证据 |
| --- | --- | --- |
| 高离群比例 | 加权中位数初始化，Huber ψ 有界裁剪，所有记录仍参与加权目标 | 20 个中心值加 10000 离群点、最高 45% 随机污染矩阵 |
| 零尺度 | 常量返回精确零尺度和点区间，MAD 零但非恒定使用跨度比例地板 | `test_zero_scale_constant_and_duplicate_atom` 与验收专项 |
| 样本权重 | 权重进入中位数、IRLS、目标、尺度和三明治方差，支持分数权重与 `1e308` 量级 | 权重等价、极端权重有限性和 240 组随机对拍 |
| 重复值 | 精确按 double 值分组，权重与平方权重分别累加 | 分离重复行与合并值结果逐字段相等 |
| 分片合并 | 多指针全局规范化排序，分片和记录顺序无关 | 12000/20000 条数据的多种切分、逆序和参考对拍 |
| 中心、尺度、目标、区间一致 | C++ 与无共享代码的 Python 参考实现按同一契约对拍 | 11 个 unittest，259 项 acceptance 检查 |
| 平移不改变尺度 | 所有分位数和残差均基于差值，MAD 与尺度具有平移不变性 | 平移 `12345.6789`、负缩放和仿射组合测试 |
| 吞吐 ≥ 200 万条/秒 | C++17 `-O3` 排序加固定轮数 IRLS，ctypes 紧凑缓冲转换 | Python 端到端中位约 273 万，C++ ABI 中位约 291 万 |
| 状态规模固定 | `HuberOptions` 为 48 字节 POD，`HuberResult` 为 416 字节固定 POD；配置对象只保存参数 | `test_fixed_abi_layout` 与 acceptance ABI 检查 |

这里的固定状态指跨调用发布的估算结果和迭代标量。一次性批处理会使用紧凑排序工作缓冲，函数返回前释放；Python `HuberEstimator` 本身只保存调参配置，不保存逐条记录。

## 验证与实测

一键运行全部检查。

```bash
bash scripts/run_checks.sh
```

也可以分步运行。

```bash
make test
python3 acceptance.py
python3 -m huber.benchmark --records 2000000 --shards 8 --repeats 5
make bench
```

最近一次完整复跑环境为 AMD Ryzen 7 9700X、16 逻辑核、Ubuntu 24.04 WSL2、g++ 13.3、Python 3.12.3。结果保存在 [artifacts/run-all-report.json](artifacts/run-all-report.json) 和 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)。

- 单元测试：`11/11` 通过，日志为 `artifacts/unit-tests.log`。
- 独立验收：`259/259` 通过，包含 240 组随机 C++/Python 参考对拍和全部硬场景。
- Python 公共 API 端到端基准：200 万条、8 分片、5 次，中位 `2,731,604` 条/秒，五次速率约 `2.64M–2.75M`。
- C++ ABI 基准：200 万条、8 分片、5 次，中位 `2,906,779` 条/秒，`--strict` 闸门退出码为 0。
- 示例三个分片共 23 条记录，中心约 `0.0476190476`，尺度约 `0.3706505546`，95% 区间约 `[-0.1644966446, 0.2597347398]`。

共享机器上的并发任务会带来几个百分点波动，因此验收使用多次速率的中位数而不是单次最好成绩。

## 目录结构

```text
include/huber.h            稳定 C ABI、选项和结果 POD
src/huber_core.cpp         加权中位数、MAD、IRLS、目标、区间和分片入口
huber/_native.py           ctypes 绑定、数组缓冲和结构映射
huber/api.py               fit、fit_shards、HuberEstimator、HuberResult
huber/reference.py         独立 Python 标准库参考实现
huber/cli.py               CSV/TSV/JSON/JSONL 命令行
huber/benchmark.py         公共 Python API 端到端基准
tests/test_huber.py        11 个确定性 unittest
acceptance.py              259 项随机对拍、硬场景和性能闸门
run_all_tests.py           构建、测试、验收、示例和 C++ 基准编排
bench/bench_huber.cpp      C++ 内核吞吐基准
examples/                  三个不同格式的示例分片和 quickstart
Makefile, build.py, build.sh, pyproject.toml
artifacts/                 本次复跑报告和日志
```

题面没有规定具体函数名、默认置信水平和区间协方差公式。本项目采用统计中最常见的 Huber T 调谐常数 `1.345`、MAD 一致性尺度和正态稳健三明治区间，并把所有口径写在代码、README 和独立参考实现中。若后续评测带有固定 API 或另一套区间公式，核心求解器可以直接复用，只需在 `huber/api.py` 或 C ABI 外层增加兼容映射。
