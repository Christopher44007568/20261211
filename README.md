# dcgn — 分布式通道分组归一化

`dcgn` 是一个从零实现的 Python/C++17 组件，用于在多个执行节点上完成显式通道分组归一化、
族统计归约、仿射参数梯度汇总、成员拓扑变化和断点恢复。运行时不依赖 NumPy、PyTorch 或网络
服务；C++ 内核会在首次使用时自动构建，也提供等价的纯 Python 内核作为无编译器回退。

当前仓库在 Ubuntu 24.04、Python 3.12.3 下验证。`bash run_all_tests.sh` 的最近一次结果为
**18 个 unittest 全部通过、`acceptance.py` 113/113 项检查通过**；默认规模
`N=16, C=64, S=4096, G=8, 4 节点` 的验收基准中位加速比为 **1.809x**，独立七轮基准为
**1.917x**，均超过“比逐组基线高 20%”的闸门；训练路径每节点可核算额外工作区为
**6144 字节**，相对该节点 `8,388,608` 字节激活体积为 **0.000732**，低于 **0.35** 上限。
详细机器可读结果见
[`artifacts/acceptance-report.json`](artifacts/acceptance-report.json) 和
[`artifacts/benchmark-report.json`](artifacts/benchmark-report.json)。

## 题面要求与实现对应

| 要求 | 实现与验证 |
| --- | --- |
| 一个样本族跨多个执行节点 | 激活采用紧凑 NCHW `(N,C,S)`。`ShardSpec` 支持按样本轴或空间轴的精确矩形分片；同一 `(sample_id, group_id)` 的 Welford 统计可由多个节点贡献并归并。 |
| 某组没有样本/元素 | `GroupSpec` 允许 `start == end` 的零通道组；归约表为每个逻辑族保留 `count=0` 的 `FamilyStats` 和稳定组 ID，不会把空组并入相邻组。 |
| 末组尺寸不足 | `GroupPlan.from_num_groups()` 采用确定性均衡切分，余数通道放入前面的组，末尾组可能较短但始终是独立区间；`from_sizes()` 可直接表达任意尾组。 |
| 执行成员变化 | 每次批处理使用节点分片生成 `topology_fingerprint`，并校验所有矩形分片恰好覆盖一次 `N×S` 网格。不同拓扑的日志目录隔离；同一全局数据按 2/4 节点重切后与整机参考一致。 |
| 从断点继续 | `CheckpointStore` 原子写入 `checkpoint.json`、float64 `gamma/beta` 和节点阶段一贡献日志。新进程运行 `dcgn.recovery_demo` 可在模拟崩溃后复用三节点日志并完成恢复。 |
| 族统计、仿射导数、恢复状态与整机一致 | 全部关键路径使用 float64。独立 `whole_machine_reference()` 用 `math.fsum` 按整机口径计算；随机对拍容差 `1e-9`，验收要求 `1e-7`。另有无 PyTorch 时跳过的 `torch.nn.GroupNorm` + autograd 对拍。 |
| 组身份任何批次不能互换 | 归约键是 `(sample_id, group_id)`，组 ID 和通道区间来自不可变 `GroupPlan`；结果按组 ID 和节点 ID 确定性排序，提交顺序反转也产生相同数组。 |
| 速度比逐组基线高 20% | C++ 串行 `dcgn_baseline_per_group_f64` 作为逐组基线；优化路径使用多节点线程并发、稳定 Welford、融合前向/仿射梯度和批量归约。验收闸门为中位 `speedup >= 1.20`。 |
| 每节点额外占用少于激活体积 35% | 原生内核不分配逐元素临时数组；归一化在统计归约后就地写入节点激活。额外内存只包括族统计、广播数组和通道梯度，基准按真实缓冲计数并报告比例。 |
| 空组计入别组或尾组漏掉均不合格 | 单元测试和验收分别断言空组零计数/独立 ID、短尾组计数等于 `group.size * S`，并与独立参考逐字段比较。 |

## 数学口径

设激活形状为 `(N,C,S)`，其中 `S = H×W`。通道组 `g` 对应半开区间
`[c_g, c_{g+1})`，组内通道数为 `C_g`。对样本 `n` 和组 `g`，归约元素数为
`M_{ng}=C_g·S`：

```text
μ_ng  = (1/M_ng) Σ x[n,c,k]
σ²_ng = (1/M_ng) Σ (x[n,c,k] - μ_ng)²
x̂     = (x - μ_ng) / sqrt(σ²_ng + ε)
y     = γ_c · x̂ + β_c
```

仿射参数是通道维 `C` 上的 `gamma` 和 `beta`，在所有样本和空间位置共享。若上游梯度为
`dout`，则：

```text
dβ_c = Σ_{n,k} dout[n,c,k]
dγ_c = Σ_{n,k} dout[n,c,k] · x̂[n,c,k]
```

节点先计算本地 Welford `(count, mean, m2)`。协调器按稳定键合并：

```text
n = n1 + n2
δ = mean2 - mean1
mean = mean1 + δ · n2 / n
m2 = m2_1 + m2_2 + δ² · n1·n2 / n
```

第二阶段把全局 `mean` 和 `inv_std` 广播给节点，节点计算本地输出和仿射梯度贡献，
再按通道求和。空族 `M=0` 不参与归一化，也没有通道输出；它在报告中保持显式空状态。

## 目录结构

```text
dcgn/
  model.py           # GroupPlan/GroupSpec/ShardSpec/FamilyStats/AffineParameters/BatchResult
  native.py          # C++ shared library 的 ctypes 绑定
  kernel.py          # 纯 Python 等价内核和内核选择
  reference.py       # 无分片、无节点顺序的 math.fsum 整机参考
  distributed.py     # NodeRuntime、分片拷贝、线程节点执行、归约和协调器
  checkpoint.py      # 原子检查点与节点贡献日志
  benchmark.py       # 速度和内存闸门
  recovery_demo.py   # 新进程崩溃/恢复演示
  cli.py             # python -m dcgn 入口
cpp/dcgn_core.cpp   # Welford、融合仿射、串行逐组基线
tools/build_native.py
tests/               # 18 个 unittest，含可选 PyTorch 对拍
examples/basic_usage.py
acceptance.py        # 113 项确定性验收
run_all_tests.sh     # 编译、单元测试、完整验收
scripts/run_checks.sh
artifacts/           # 验收报告、基准和运行日志
```

## 快速运行

```bash
bash run_all_tests.sh
```

该脚本依次执行编译检查、`python3 -m unittest discover -s tests -v` 和
`python3 acceptance.py`，日志写入 `artifacts/unit-tests.log` 与
`artifacts/acceptance-run.log`。当前隔离环境若遮蔽了真实用户站点包，脚本会补充
`/home/hj/.local/lib/python3.12/site-packages`，因此可选的 PyTorch 对拍也会运行；
缺少 NumPy/PyTorch 时相关测试自动跳过，核心功能不受影响。

也可以分开运行：

```bash
python3 tools/build_native.py
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 examples/basic_usage.py
python3 -m dcgn.benchmark --repeats 7 --json artifacts/benchmark-report.json
```

断点恢复演示会故意在第一阶段后返回 `42`，表示模拟崩溃：

```bash
python3 -m dcgn.recovery_demo --workdir /tmp/dcgn-recovery --stage first
# return code is 42
python3 -m dcgn.recovery_demo --workdir /tmp/dcgn-recovery --stage resume
cat /tmp/dcgn-recovery/recovery-result.json
```

恢复阶段在全新 Python 进程中读取检查点和三节点日志，复用阶段一统计，并与整机参考比较。
最近一次结果中输出、`gamma` 梯度和 `beta` 梯度的最大相对误差分别约为
`1.25e-12`、`2.79e-15` 和 `8.02e-15`。

## Python API

```python
from array import array
from dcgn import (
    AffineParameters, GroupPlan, spatial_partition,
    build_nodes, DistributedGroupNorm, whole_machine_reference, compare_batch_result,
)

N, C, S = 4, 7, 32
plan = GroupPlan.from_num_groups(C, 3)  # [0,3), [3,5), [5,7)

x = array("d", ...)          # length N*C*S, NCHW
dout = array("d", ...)       # optional upstream gradient
affine = AffineParameters(
    array("d", [1.0] * C),
    array("d", [0.0] * C),
)

shards = spatial_partition(
    ["node-0", "node-1", "node-2"], N, S, spatial_sizes=[12, 10, 10]
)
nodes = build_nodes(shards, x, plan, S, dout)

coordinator = DistributedGroupNorm(
    plan, affine, kernel="native", store="artifacts/checkpoint", parallel=True
)
result = coordinator.run_batch("batch-0001", nodes, N, S)

reference = whole_machine_reference(x, plan, N, S, affine, dout)
assert compare_batch_result(result, reference, tolerance=1e-10) == []

print(result.family_stats[(0, plan.group_ids[-1])].count)
print(result.gamma_grad, result.beta_grad)
```

自定义空组和尾组可以直接声明：

```python
plan = GroupPlan.from_sizes(
    channels=6,
    sizes=[2, 0, 4],
    group_ids=["main-a", "explicit-empty", "short-tail"],
)
```

从检查点恢复仿射参数和计划：

```python
coordinator = DistributedGroupNorm.from_store("artifacts/checkpoint")
```

## 性能与内存口径

基准同时运行两条路径：

1. `baseline`：C++ 串行、逐组执行 Welford 统计、归一化和仿射梯度，代表题目要求的
   “逐组计算基线”。
2. `optimized`：把空间维切成 4 个节点分片，Python 线程并发调用原生内核；协调器完成
   Welford 归约、广播统计、梯度求和。分片拷贝在计时外准备，节点输出保留在本地，不把
   全局组装计入节点计算。

计时使用 `time.perf_counter()` 和多轮中位数。内存比例使用每个节点真实持有的
float64 统计数组、广播数组和通道梯度计算：

```text
ratio = extra_workspace_bytes / (sample_count_local * channels * spatial_count_local * 8)
```

内核在统计完成后就地写回节点激活，不分配与激活同尺寸的临时数组；需要输入梯度时可在
后续版本扩展独立输出缓冲，当前需求明确要求的是仿射参数导数，因此默认不分配 `dx`。

## 验证覆盖

- `tests/test_group_plan.py`：均衡尾组、`G>C` 空组、中间空组、重叠/缺口/重复 ID。
- `tests/test_distributed_parity.py`：跨节点族、不均匀尾分片、空组、样本分片、成员数变化、
  提交顺序、组身份、纯 Python 回退。
- `tests/test_checkpoint_recovery.py`：日志复用、仿射状态恢复、新进程崩溃恢复、拓扑隔离。
- `tests/test_benchmark_contract.py`：内存核算和无逐元素临时缓冲。
- `tests/test_torch_reference.py`：可选 PyTorch `GroupNorm` 前向与 autograd 梯度对拍。
- `acceptance.py`：48 组随机矩阵、硬边界、恢复子进程、113 项检查和性能/内存闸门。
