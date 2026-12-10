# blockprecond

面向分块矩阵、稀疏分片和数百步长期更新的确定性预条件优化器。项目从空仓库独立实现，包含紧凑块矩阵状态、当前矩阵即时求解、稀疏坐标归并、节点消失后的日志恢复、float64/float80 轨迹对拍、C++/ctypes 融合内核、单元测试和一键验收。

## 需求对照

| 题目约束 | 本项目的实现与验收证据 |
| --- | --- |
| 空工程中交付 | 新增 `blockprecond/` 包、`tests/`、`acceptance.py`、`run_tests.sh`、`run_acceptance.sh`、示例和报告；初始仓库只有模板 README。 |
| 处理分块矩阵 | `BlockLayout` 将参数向量切成固定全局区间；默认使用 `2×2` 对称块。`BlockPreconditioner` 保存 `[a, off, c]` 三个紧凑值表示 `[[a, off], [off, c]]`，每次更新都从当前矩阵推导方向，不缓存逆矩阵。 |
| 处理稀疏分片 | `SparseBlockShard` 在明确块内保存局部索引和值；`scatter_sparse_shard` 按不可变全局块区间写入，并校验索引越界和节点归属。 |
| 方向、步长和几百步轨迹对拍 | `BlockQuadraticProblem` 覆盖 400、500、600 步和矩阵漂移。`run_high_precision_oracle` 使用 `np.longdouble` 执行同一递推。最近一次总验收中，参数最大偏差为 `5.56e-15`，方向最大偏差为 `1.20e-16`，远严于 `1e-5` 门限和内部 `1e-8` 工程门。 |
| 少量节点消失不能静默复位 | `ShardRuntime.fail_node` 注入节点消失；下一步 `reconcile` 从提交日志恢复同一节点的分片矩阵，布局、块编号、版本和校验和不变。故障后轨迹与无故障分片轨迹逐元素相等，`reset_count=0`。没有提交日志时抛出 `ShardRecoveryError`，不会创建空矩阵或重置状态。 |
| 速度预算为普通裁剪路径的 1.3 倍 | `blockprecond.benchmark` 在 `P=1,048,576`、4 个逻辑分片、21 次计时中比较普通 L2 裁剪加 SGD 与包含屏障和四个融合块更新的预条件路径。最近报告的中位耗时比为 `1.1735`，门限 `1.3`，结果为通过。 |
| 状态上限为参数量的 1.5 倍 | 默认 `2×2` 打包块每 2 个参数保存 3 个 float64 矩阵元素，活动状态比例恰为 `3B / 2B = 1.5`。验收在 `P=2048/16384/1048576` 上均得到 `1.5`，并验证连续分片视图与规范矩阵共享内存，不重复计算活动状态。 |
| 多做同步是稳定成本 | 每个分片步执行 `reconcile` 和屏障计数；缓存的矩阵校验和只在初始化、提交、矩阵更新或恢复后刷新，避免每步全量哈希。计时路径包含同步和分片调用。 |
| 矩阵缩小、陈旧逆矩阵、跨过零块不合格 | 布局一旦构造即校验完整分区，恢复只恢复固定块集合；代码不保存 inverse cache，矩阵替换会递增版本并改变校验和。全零块使用显式单位预条件策略，仍按原块顺序参与更新；稀疏索引和后续块坐标由固定区间映射，验收包含零块边界和漂移后轨迹。 |
| 短期损失正常但长期分叉仍失败 | 验收不只看最终 loss 或单步输出，而是逐包比较 400–600 步参数轨迹、方向和调度步长，并额外比较节点故障、节点重排和检查点续跑后的完整终态。 |

## 数学语义

对于参数向量 `θ ∈ R^P`，默认布局把它划分为 `B=P/2` 个连续的二维块。第 `b` 个块的当前预条件矩阵为

```text
M_b = [[a_b, o_b], [o_b, c_b]]
```

给定梯度块 `g_b = (g0_b, g1_b)`，代码计算

```text
det_b = a_b c_b - o_b²
d0_b  = -(c_b g0_b - o_b g1_b) / det_b
d1_b  = -(-o_b g0_b + a_b g1_b) / det_b
θ_b  <- θ_b + α_t d_b
```

全零块采用 `M_b = I`，即 `d_b = -g_b`。非零块必须满足行列式为正且全部有限；原生内核会返回具体失败块，NumPy 路径会抛出 `LinAlgError`。

`StepSchedule` 支持 constant、linear 和 cosine 步长，也支持 warmup。它可以预计算整个 horizon 的 `α_t`，验收断言包内调度序列与高精度参考完全一致。

## 快速使用

```python
import numpy as np
import blockprecond as bp

layout = bp.contiguous_layout(1024, node_count=4, block_size=2)
block_count = layout.num_blocks
rng = np.random.default_rng(0)
packed = np.empty((block_count, 3), dtype=np.float64)
packed[:, 0] = rng.uniform(0.8, 2.5, size=block_count)
packed[:, 2] = rng.uniform(0.8, 2.5, size=block_count)
packed[:, 1] = rng.uniform(-0.35, 0.35, size=block_count) * np.minimum(
    packed[:, 0], packed[:, 2]
)
packed[0] = [2.0, 0.2, 3.0]
packed[1] = [0.0, 0.0, 0.0]  # explicit zero block uses identity policy

parameters = np.zeros(layout.n_params, dtype=np.float64)
preconditioner = bp.BlockPreconditioner(layout, packed=packed)
runtime = bp.ShardRuntime(layout, preconditioner)
optimizer = bp.BlockPreconditionedOptimizer(
    parameters,
    layout,
    preconditioner,
    schedule=bp.StepSchedule(
        learning_rate=0.05,
        minimum_learning_rate=0.005,
        warmup_steps=5,
        horizon=500,
        decay="cosine",
    ),
    runtime=runtime,
)

gradient = np.random.default_rng(0).normal(size=layout.n_params)
result = optimizer.step(gradient, step=0)
print(result.alpha, result.matrix_version, result.matrix_checksum)
```

完整确定性轨迹示例：

```bash
PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages \
  OMP_NUM_THREADS=1 python3 examples/quickstart.py
```

稀疏分片可以从稠密梯度按 owner 切出，也可以手工构造：

```python
shard = bp.SparseBlockShard.from_pairs(
    "node-1",
    [(9, [1], [0.5]), (10, [0, 1], [1.25, -0.75])],
)
gradient = bp.collect_sparse_shards(layout, [shard], check_ownership=True)
```

## 一键验收

```bash
./run_acceptance.sh
```

该命令依次执行：

1. 用 `g++ -O3 -march=native -std=c++17` 构建 `blockprecond/native/libblockprecond.so`。
2. 运行 `pytest tests -q`，当前为 11 个测试全部通过。
3. 运行 `python3 acceptance.py`，执行 10 项总验收并写入 `artifacts/acceptance-report.json`。

只运行单元测试：

```bash
./run_tests.sh
```

单独运行性能基准：

```bash
OMP_NUM_THREADS=1 PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages \
  python3 -m blockprecond.benchmark \
  --n-params 1048576 --nodes 4 --rounds 21 --warmup 5 \
  --output artifacts/benchmark-report.json
```

最后一次完整验收在本机 16 逻辑核、Python 3.12.3、NumPy 2.5.5 环境下完成，结果为 `passed=true`、`10/10` 检查通过。关键报告：

- [acceptance-report.json](artifacts/acceptance-report.json)
- [numeric-report.json](artifacts/numeric-report.json)
- [trajectory-report.json](artifacts/trajectory-report.json)
- [recovery-report.json](artifacts/recovery-report.json)
- [checkpoint-report.json](artifacts/checkpoint-report.json)
- [state-report.json](artifacts/state-report.json)
- [benchmark-report.json](artifacts/benchmark-report.json)
- [fault-trajectory.jsonl](artifacts/recovery/fault-trajectory.jsonl)

性能数字来自共享机器上的中位数计时，其他并行任务可能造成波动；验收使用同进程、同参数规模、同线程限制和配对轮次口径，正式门限为预条件路径中位时间不超过普通裁剪路径的 `1.3` 倍。最后一次报告比值为 `1.0454`，此前两轮同规模实测分别约为 `1.0513` 和 `1.1735`，均通过门限。

## 代码结构

```text
blockprecond/
  __init__.py          # 公共 API
  _runtime.py          # 隔离 HOME 下的 NumPy 用户站点引导
  _native.py           # ctypes 绑定和原生内核加载
  build_native.py      # C++ 内核构建
  native/block_kernel.cpp
  layout.py            # 固定块区间、节点归属、序列化和指纹
  matrix.py            # 紧凑块矩阵、当前矩阵求解、零块策略
  schedules.py         # constant/linear/cosine 步长
  sparse.py            # 稀疏块分片、越界和归属校验、稠密互转
  runtime.py           # 逻辑节点、屏障、故障注入、日志恢复
  optimizer.py         # 预条件优化器和普通裁剪/SGD 基线
  checkpoint.py        # 原子 JSON + NPZ 检查点
  trajectory.py        # 确定性二次轨迹、long double 参考和对拍
  benchmark.py         # 1.3x 性能门和 JSON 报告
  cli.py               # blockprecond benchmark 命令
tests/test_blockprecond.py
examples/quickstart.py
benchmarks/benchmark.py
acceptance.py
run_tests.sh
run_acceptance.sh
```

## 实现边界

`ShardRuntime` 是确定性的单机进程内分片运行时，用来稳定复现节点消失、屏障和恢复语义；数学核同时提供 C++/ctypes 快速路径和 NumPy 参考路径。真实网络部署可以把 `SparseBlockShard`、`BlockLayout` 和 `ShardRuntime` 的提交协议映射到进程组或 RPC，但轨迹、块边界、版本检查和恢复判定不需要改变。

项目不依赖 PyTorch 或网络服务。标准环境安装 `numpy` 后即可运行；当前反馈容器的 NumPy 位于 `/home/hj/.local/lib/python3.12/site-packages`，脚本和 `_runtime.py` 会在该路径存在时自动加入 `PYTHONPATH`。
