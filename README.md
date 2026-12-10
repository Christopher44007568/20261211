# 参数组梯度裁剪器

从零实现的参数组级 L2 梯度裁剪库。每个参数组独立计算组内所有张量的范数和裁剪系数，支持极小范数、悬殊组大小、空组、线程/进程 worker、崩溃恢复、幂等重放和并发范数隔离。

实现使用 Python 3.10+ 与 NumPy，不依赖 PyTorch 或外部服务。

## 需求对照

| 题目要求 | 实现与验证 |
| --- | --- |
| 从空白目录构建 | 当前仓库包含完整包、测试、验收器、基准、示例和运行脚本，初始仓库只有模板 README。 |
| 多个 worker | 提供 `ThreadGroupClipper`、`ProcessParallelClipper` 和持久化 `ProcessActorClipper`。基准使用 8 个 fork 进程 actor，按参数量贪心均衡分组。 |
| 极小范数 | `stable_group_norm` 先按组内最大绝对值缩放，再用 `longdouble` 分块累加。`1e-300` 量级范数不会因平方下溢变成 0，验收误差为 0。 |
| 不同组大小 | 测试覆盖 1 元素、3 元素、17/137/999 元素、二维矩阵、2000/3000 元素组和空张量组。基准包含 64 个组、256 个张量、16,636,260 个参数。 |
| 空组 | 空参数/梯度列表和零元素张量都生成明确的 `GroupStepRecord`，范数为 0、系数为 1，并参与步骤顺序和恢复日志。 |
| 更新前后范数 | 每条记录保存 `pre_gradient_norm`、`post_gradient_norm`、`clip_coefficient`、`parameter_norm_before`、`update_norm`、`parameter_norm_after`。 |
| 累计参数轨迹与单机基准一致 | 8 步随机调度下，线程和进程路径的逐参数最大相对误差、逐字段记录误差均为 0；单元测试覆盖 3 到 4 步轨迹，验收门槛为 `1e-6`。 |
| 故障恢复不重复裁剪 | 恢复协议先原子保存 pre/post 快照并写 `PREPARED`/`COMMITTED`。崩溃后遇到未提交步骤会恢复 pre 快照并只重放一次；已提交步骤直接恢复 post 状态并返回 `replayed=True`。真实子进程在裁剪后 `os._exit(97)`，恢复后最终轨迹与串行基准完全一致，A 组 step 0 只有一个 `COMMITTED`。 |
| 吞吐达到串行路径 1.6 倍 | 同一裁剪、范数、参数更新内核下，8 worker 持久进程路径多次运行的中位加速约 `3.92x` 到 `4.70x`，门槛为 `1.6x`。 |
| 临时资源低于参数量 20% | 范数和更新均使用有界分块。保守按每 worker 三个 `longdouble` 块和一个 float64 更新块计算，8 worker 的临时字节上界为 7,340,032 字节，相对 16,636,260 个 float64 参数的存储为 `5.52%`；按块元素数口径为 `3.15%`。 |
| 不能混算参数组 | 范数只遍历当前 `ParamGroup` 的张量。组记录以 `(step, group_id)` 为键，`NormRegistry` 使用嵌套字典和锁，没有全局共享当前范数变量。 |
| 不能跳过空组或使用旧范数 | 所有组都进入同一轮调度和记录列表；每一步都从当前梯度重新计算范数，恢复计划保存当步范数和系数，重放使用该计划。 |
| 总范数正确但组间尺度错位不通过 | 验收逐组比较范数、系数、裁剪后梯度和参数轨迹，而不是只比较所有组的总范数。专门的 `independent_group_scales_not_mixed` 检查使用系数 0.5 和 0.01 的两个尺度不同的组。 |
| 恢复组与另一组并发时范数不覆盖 | 并发测试用 `Barrier(2)` 强制恢复中的 A 组和正常更新的 B 组同时进入 apply 后边界，再校验两个键的范数和参数轨迹。 |

## 裁剪语义

对于一个参数组的全部梯度张量 \(G_{g,k}\)，组范数为

\[
N_g = \sqrt{\sum_k \|G_{g,k}\|_2^2}
\]

裁剪系数为

\[
c_g =
\begin{cases}
1, & N_g \le M_g,\\
M_g / N_g, & N_g > M_g.
\end{cases}
\]

随后该组所有梯度乘以同一个 `c_g`。不同组的 `M_g` 可以不同。

`process_group` 在裁剪后执行确定性 SGD 轨迹更新 `P <- P - learning_rate * G_clipped`，用于累计参数轨迹对拍。若要接入自己的优化器，使用 `clip_group` 或直接调用 `stable_group_norm` 与 `apply_clip_coefficient`，后者只修改梯度且不更新参数。

## 快速开始

```python
import numpy as np
from group_clipper import ParamGroup, SerialGroupClipper, ProcessActorClipper

groups = [
    ParamGroup(
        "attention",
        params=[np.random.default_rng(0).normal(size=(128, 64))],
        grads=[np.random.default_rng(1).normal(scale=2.0, size=(128, 64))],
        max_norm=1.0,
        learning_rate=0.01,
    ),
    ParamGroup(
        "embedding",
        params=[np.random.default_rng(2).normal(size=(4096, 32))],
        grads=[np.random.default_rng(3).normal(scale=1e-4, size=(4096, 32))],
        max_norm=10.0,
        learning_rate=0.001,
    ),
    ParamGroup("empty", [], [], max_norm=1.0),
]

records = SerialGroupClipper().step(groups, step=0)
for record in records:
    print(record.group_id, record.pre_gradient_norm, record.post_gradient_norm, record.clip_coefficient)

with ProcessActorClipper(groups, workers=4) as clipper:
    parallel_records = clipper.step(step=0)
```

完整示例见 [examples/quickstart.py](/home/hj/userfeedback2/uid5-0007/examples/quickstart.py)。

## 并发入口

- `ThreadGroupClipper(workers=4).step(groups, step)` 使用线程池处理互不相交的 NumPy 数组。
- `ProcessParallelClipper(workers=4)` 是进程池上下文管理器，每个任务处理一个组，并把更新后的数组返回父进程。
- `ProcessActorClipper(groups, workers=8)` 创建持久 fork worker。每个 worker 拥有一个不相交组分区，适合多轮训练和吞吐基准。调用 `step(step, return_states=True)` 可取得 worker 内最终数组快照。

输出记录保持输入 `groups` 的顺序，即使 worker 完成顺序不同。

## 故障恢复

`DurableGroupClipper(state_directory)` 将状态写入：

- `journal.jsonl`：只追加的 `PREPARED` 和 `COMMITTED` 事件。
- `checkpoints/<operation_id>.pre.npz`：步骤开始前的参数和梯度快照。
- `checkpoints/<operation_id>.post.npz`：步骤提交前的裁剪和更新后快照。

处理一个 `(step, group_id)` 时：

1. 计算当步计划，保存 pre 快照和 `PREPARED`。
2. 应用裁剪和更新。
3. 保存 post 快照。
4. 追加 `COMMITTED` 并发布到 `NormRegistry`。

若恢复时发现 `PREPARED` 但没有 `COMMITTED`，程序恢复 pre 快照并使用原计划重放。若发现 `COMMITTED`，程序恢复 post 快照并跳过该步计算。相同 `(step, group_id)` 的提交事件只允许一条。

真实进程场景可通过 CLI 复现：

```bash
python3 -m group_clipper.recovery_cli init --directory /tmp/group-clipper-scenario
python3 -m group_clipper.recovery_cli crash-a --directory /tmp/group-clipper-scenario
# crash-a 在裁剪后硬退出，返回码为 97
python3 -m group_clipper.recovery_cli resume --directory /tmp/group-clipper-scenario
python3 -m group_clipper.recovery_cli resume --directory /tmp/group-clipper-scenario
```

验收器会自动在临时目录运行该场景，并与单机串行轨迹比较。

## 验证命令

```bash
./run_tests.sh
./run_acceptance.sh
python3 benchmarks/benchmark.py --output artifacts/benchmark-report.json --rounds 9
```

当前验证结果：

- `python3 -m unittest discover -s tests -v`：9 个测试全部通过。
- `pytest tests -q`：9 个测试、168 个子测试全部通过。
- `python3 acceptance.py`：12/12 项检查通过，报告写入 [artifacts/acceptance-report.json](/home/hj/userfeedback2/uid5-0007/artifacts/acceptance-report.json)。
- 基准报告写入 [artifacts/benchmark-report.json](/home/hj/userfeedback2/uid5-0007/artifacts/benchmark-report.json)。
- 完整日志见 [artifacts/run-acceptance-final.log](/home/hj/userfeedback2/uid5-0007/artifacts/run-acceptance-final.log)。

脚本会在普通 `python3` 找不到 NumPy 时，自动加入本机 `/home/hj/.local/lib/python3.12/site-packages`。这是当前运行环境 `HOME` 被重定向到 relay 目录导致的路径问题；在标准虚拟环境或已安装 NumPy 的环境中不需要该逻辑。

## 目录结构

```text
group_clipper/
  __init__.py          # 公共 API
  _runtime.py          # NumPy 路径引导
  groups.py            # ParamGroup 和 GroupStepRecord
  core.py              # 稳定范数、裁剪数学、串行基准
  registry.py          # 按 (step, group_id) 隔离的范数注册表
  parallel.py          # 线程、进程池和持久 actor worker
  recovery.py          # WAL、快照、幂等恢复和并发协调
  recovery_cli.py      # 真实子进程崩溃/恢复场景
  scenarios.py         # 确定性恢复夹具
  benchmark.py         # 吞吐和资源门禁
tests/
  test_group_clipper.py
benchmarks/
  benchmark.py
examples/
  quickstart.py
acceptance.py
run_tests.sh
run_acceptance.sh
```

## 测量口径

吞吐比较的是同一工作负载上的完整 `step` 内核，包括组范数、裁剪系数、梯度缩放、SGD 更新和参数范数记录。串行路径在主进程逐组执行；并行路径使用持久进程 actor，计时包含向所有 worker 发送步骤和收集记录的屏障时间，不包含一次性进程创建和数据分发。

临时资源统计的是算法分块工作区的保守上界，不包括参数、梯度、Python 运行时和 worker 进程的常驻模型存储。报告同时记录父进程和子进程的 `VmHWM/RUSAGE` RSS 作为运行背景数据。
