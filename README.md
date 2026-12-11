# multi-state-transition-stats

`multi-state-transition-stats` 是一个从零实现的 Python 多状态转移统计组件。它只依赖 Python 3.10+ 标准库，用稀疏整数边表统计有序状态序列中的相邻转移，输出逐边计数、条件转移概率、Wilson 置信区间和支持状态。

组件面向分片到达、标签重命名、缺失观测、空分片、同刻转移和断点恢复场景。分片顺序、批次边界、标签显示名称和检查点恢复都不会改变最终计数矩阵。

## 需求对照

| 题面要求 | 实现与验证 |
| --- | --- |
| 空项目新功能 | 仓库新增 `state_transitions/` 包、25 个 unittest、`acceptance.py`、CLI、示例和性能脚本。 |
| 缺失状态 | 默认 `missing_policy="break"`。`None`、空字符串、空白、`NaN` 和常见缺失词只断开邻接，不写入默认状态。另有 `error` 和 `explicit` 策略。测试覆盖 `None`、`""`、空白、`缺失`、`unknown`、`NaN` 和自定义 `-1`。 |
| 同名重标签 | 每个分片可携带独立 `mapping`。同一个原始名 `x` 在两个分片中可以分别映射到 `A` 和 `B`，不会按原始字符串错误合并。 |
| 标签重命名不能改变矩阵 | `TransitionReport.renamed()` 只转换标签，不重算计数。单元测试逐边比较重命名前后的计数和概率，也验证一对一重命名与显式折叠合并。 |
| 空分片 | `Shard()`、空 `sequences`、只有映射的分片和空 JSONL 行都返回明确的 `empty_transitions` 状态，不创建状态或边。 |
| 同时转移 | 直接边记录可携带相同 `timestamp`。同刻的多条边按输入逐条计数；观测记录按 `position/index/order` 和原始顺序稳定排序。 |
| 恢复点 | 支持 `resume_from` 边界状态、原子 JSON 检查点、`TransitionCounter.from_checkpoint()` 续算，以及 `event_id` 幂等去重。验收比较检查点恢复后的完整矩阵。 |
| 计数、概率和置信状态与完整序列一致 | `acceptance.py` 运行 120 组随机序列，并与独立朴素字典参考逐边比较计数和概率。任何单边计数错误都会失败，不只比较行概率之和。 |
| 每秒至少 150 万次转移 | 150 万转移的 5 轮基准中，稠密标签、分片重命名和 512 状态稀疏真实边场景的中位速率均高于 `1,500,000`。最新证据见 [acceptance-report.json](artifacts/acceptance-report.json) 和 [benchmark-report.json](artifacts/benchmark-report.json)。 |
| 状态只随真实状态对增长 | 热路径常驻状态是 `{(source_id, target_id): count}` 稀疏字典和源/目标总数数组，不预分配 `S × S` 矩阵。不同边数等于实际出现的状态对数量。 |
| 成本边界是多一次全局状态对齐 | 更新路径为每条转移平均 O(1)。报告阶段对规范标签做一次确定性排序和稀疏边投影，复杂度为 O(S log S + E)。完整矩阵是报告输出，不是累积器热状态。 |
| 缺失塞入默认状态或重复计边直接失败 | 代码没有 `UNKNOWN` 默认填充路径。重复的相同真实转移会正常累加；相同 `event_id` 或重复分片 ID 才按投递重复处理。验收包含专门的逐边计数和幂等检查。 |
| 单状态序列不能产生虚假跨状态转移 | `["ONLY"]` 不产生边且行概率为 `null`。`["ONLY", "ONLY", "ONLY"]` 只产生真实自环 `ONLY -> ONLY`，不会产生任何其他状态边。 |

## 快速使用

在仓库根目录可直接运行，无需安装第三方依赖。

```python
from state_transitions import TransitionCounter

counter = TransitionCounter(min_row_support=30)
counter.add_sequence(["A", "A", "B", "A", "C", "B"])

report = counter.report()

print(report.edge_count_for("A", "B"))       # 1
print(report.probability("A", "B"))          # 1 / 3
print(report.confidence_rows["A"])

for edge in report.edges:
    print(edge.source, edge.target, edge.count, edge.probability)
```

也可以使用一次性函数。

```python
from state_transitions import compute_transitions

report = compute_transitions([
    ["A", "B", "A"],
    ["B", "C", "A"],
])
print(report.as_dict())
```

需要安装控制台命令时执行 `python3 -m pip install -e .`，然后使用 `state-transitions`。不安装也可以用 `python3 -m state_transitions`。

## 统计口径

对于一条有序序列 `s_0, s_1, ..., s_n`，每个相邻有效状态对形成一条转移。

```text
C[a, b] = 序列中相邻位置满足 s_i = a 且 s_{i+1} = b 的次数
R[a]    = Σ_b C[a, b]
P(b | a) = C[a, b] / R[a]
```

自环 `a -> a` 是真实相邻转移，正常计数。只有一个观测状态的序列没有相邻对，因此不生成边。

当 `R[a] = 0` 时，概率矩阵中的对应值是 `null`，置信状态是 `no_outgoing_transitions`。组件不会把零分母改成零概率。

每条边使用 Wilson score 区间。默认置信水平为 `0.95`，源行支持数小于 `min_row_support` 时标记为 `low_support`，否则标记为 `supported`。这些字段完全由整数计数在报告阶段计算，分片合并后与整批序列一致。

## 缺失状态语义

默认策略是 `break`。

```python
counter = TransitionCounter(missing_policy="break")
counter.add_sequence(["A", "B", None, "C", "A"])
```

该例只计数 `A -> B` 和 `C -> A`。缺失值不会变成 `"UNKNOWN"`、`"default"` 或任何规范状态，也不会跨缺失位置桥接 `B -> C`。

支持三种策略。

```python
TransitionCounter(missing_policy="break")    # 默认，断开邻接并记录 missing_count
TransitionCounter(missing_policy="error")    # 遇到缺失立即抛出 MissingStateError
TransitionCounter(missing_policy="explicit") # 保留可区分的显式缺失状态
```

默认缺失词包括 `None`、空字符串、纯空白、`NaN`、`null`、`none`、`nan`、`na`、`n/a`、`missing`、`unknown`、`?`、`？`、`缺失`、`空` 和 `未知`。可以通过 `missing_values={-1, "N/A"}` 增加业务缺失码。

## 分片、重标签和恢复点

分片可以包含多条完整序列、轨迹对象、直接边或观测记录。

```python
from state_transitions import Shard, Trajectory, TransitionCounter

counter = TransitionCounter()

counter.add_shard(Shard(
    sequences=[["x", "y", "x"]],
    mapping={"x": "A", "y": "B"},
    shard_id="shard-1",
))

counter.add_trajectory(Trajectory(
    trajectory_id="trace-7",
    states=["B", "C", "A"],
    mapping={"B": "B", "C": "C", "A": "A"},
))

counter.add_shard(Shard(
    sequences=[["D", "A"]],
    prefixes={0: "C"},  # 上一分片最后一个已确认状态
    shard_id="shard-2",
))
```

`prefixes` 或 `Trajectory.resume_from` 用来计算跨分片边界的那条边。若分片在状态 `C` 后切出，下一片从 `D` 开始，恢复点 `C` 会产生 `C -> D`。

检查点保存标签、稀疏边计数、累计统计和可选事件 ID。

```python
counter.save_checkpoint("artifacts/checkpoint.json")
restored = TransitionCounter.from_checkpoint("artifacts/checkpoint.json")
restored.add_sequence(["D", "A"], resume_from="C")
report = restored.report()
```

直接边可以带稳定事件 ID。相同 `event_id` 的重复投递只计一次，并增加 `duplicate_event_count`。没有事件 ID 的重复出现仍代表真实重复转移，会正常累加。

多个计数器可以合并。合并按规范标签相加稀疏边计数，因此交换分片顺序或合并顺序不影响结果。

```python
merged = TransitionCounter().merge(left_counter).merge(right_counter)
```

## 输入格式

CLI 和 `state_transitions.io.add_document` 支持 JSON 或 JSONL。

每行可以是一条状态序列。

```json
["A", "B", "A"]
```

可以是带映射的轨迹。

```json
{"states": ["x", "y", "x"], "mapping": {"x": "A", "y": "B"}}
```

可以是直接转移记录，也可以把多条记录放在一个 JSON 数组中。

```json
{"from_state": "A", "to_state": "B", "timestamp": 1}
```

观测记录支持按序列 ID 分组和位置排序，常见字段别名包括 `sequence_id/session_id/trace_id/序列ID`、`state/label/status/状态/标签`、`position/index/order/位置` 和 `timestamp/time/时间`。

示例输入位于 [examples/sequences.jsonl](examples/sequences.jsonl)，可运行 [examples/quickstart.py](examples/quickstart.py) 查看输出。

## 命令行

计算报告并写入 JSON。

```bash
python3 -m state_transitions compute \
  --input examples/sequences.jsonl \
  --output artifacts/transition-report.json
```

从标准输入读取。

```bash
cat examples/sequences.jsonl | python3 -m state_transitions compute --input -
```

运行性能基准。

```bash
python3 -m state_transitions benchmark \
  --transitions 1500000 \
  --states 64 \
  --rounds 5 \
  --output artifacts/benchmark-report.json
```

## 报告结构

`TransitionReport.as_dict()` 包含以下主要字段。

- `states`：确定性排序后的规范状态。
- `count_matrix`：完整状态到状态的整数计数矩阵，未出现的边为 0。
- `probability_matrix`：条件概率矩阵，零分母行对应值为 `null`。
- `edges`：只包含真实出现的边，每条边有计数、概率、Wilson 区间和置信状态。
- `confidence.rows`：每个源状态的支持数、入边支持数和状态。
- `missing_count`、`sequence_count`、`empty_sequence_count`、`duplicate_event_count` 和 `shard_count`。
- `status` 与顶层 `confidence_state`：`empty`、`supported`、`mixed_support` 或 `low_support`。

累积器内部的 `edges` 是稀疏映射。报告中的完整矩阵便于调用方直接查询；需要处理极高基数状态时，应优先使用 `report.edges`。

## 验证

运行单元测试。

```bash
./run_tests.sh
```

运行完整端到端验收，包括单元测试、手工样例、契约边界、120 组随机精确差分、分片和恢复等价、CLI 样例及吞吐闸门。

```bash
./run_acceptance.sh
```

运行全部检查。

```bash
./run_checks.sh
```

也可以使用 Make 入口。

```bash
make test
make acceptance
make check
```

最近一次验收结果保存在 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)，单元测试日志保存在 [artifacts/unittest.log](artifacts/unittest.log)，验收终端输出保存在 [artifacts/acceptance-run.log](artifacts/acceptance-run.log)。性能数字会随机器负载变化，验收脚本每次重新测量并写入报告。

## 目录

```text
Makefile             test/acceptance/benchmark shortcuts
state_transitions/
  __init__.py        公开 API
  counter.py         流式计数、分片、合并和检查点
  report.py          矩阵、概率、Wilson 区间和重命名
  confidence.py      Wilson score 区间与支持状态
  states.py          缺失识别和标签映射
  reference.py       独立朴素参考与逐边比较
  io.py              JSON/JSONL 输入和记录分组
  benchmark.py       确定性吞吐基准
  cli.py             命令行入口
tests/
  test_transition_stats.py
acceptance.py        端到端验收和性能闸门
benchmarks/
  bench_throughput.py
examples/
  quickstart.py
  sequences.jsonl
artifacts/            测试、验收和基准证据
```
