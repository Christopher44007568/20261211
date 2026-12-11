# pair-preference-evaluator

`pair_preference` 是一个零第三方运行时依赖的 Python 成对模型偏好评估器。它从乱序分片和混合质量投票中构建规范化模型对计数，输出偏好排序、成对胜率、Wilson 置信区间、位置偏置诊断和可区分的数据质量状态。

## 硬性语义

- 模型对始终按稳定模型 ID 规范化为无序键 `(low_id, high_id)`。交换 `left_model/right_model` 或交换槽位选择的表达不会改变模型身份、计数、胜率、置信区间和排序。
- 同一 `vote_id/comparison_id/ballot_id/id` 的重复投票只计一次；重复记录计入 `duplicate_votes`，不会二次增加胜率分子或分母。
- 没有投票身份的记录默认视为不同选票，因为同模型对、同结果的两次合法投票可能本来就应分别计数。完全相同的重放行可设置 `EvaluatorConfig(duplicate_policy="content")` 按规范化内容去重；`deduplicate_votes=False` 可显式关闭幂等处理。
- 缺少一侧模型的记录进入 `missing_one_side` 或 `missing_both_sides`，不会被补成平局。
- 真实平局单独累计 `ties` 和 `tie_rate`，并给出 `tie_only` 等有限状态。
- 分片按任意到达顺序合并；所有计数都是整数加法，合并结果与整批处理一致。
- 报告不包含时间戳或随机数，相同输入和配置的 JSON 输出可逐字节复现。
- 聚合状态只包含每个活跃无序模型对的固定计数块，数量为 `O(active model pairs)`，不随投票数、重复次数或分片数增长。调用级去重集合只在延迟批处理期间存在，返回后释放。

## 快速开始

```bash
bash run_all_tests.sh
python3 examples/quickstart.py
python3 -m pair_preference.benchmark --records 2000000 --repeats 7 \
  --output artifacts/benchmark-report.json
python3 acceptance.py
```

也可以直接安装为本地包或使用 CLI：

```bash
python3 -m pair_preference evaluate records.jsonl --output report.json
pair-preference evaluate records.json --ranking-basis tie_adjusted
```

JSONL 每行一个比较对象。普通 JSON 文件可以是记录数组，或包含 `records` 数组的对象。

## 输入契约

### 推荐字典形式

```python
record = {
    "vote_id": "vote-0001",
    "left_model": "model-a",
    "right_model": "model-b",
    "outcome": "model-a",  # 也可以是 "model-b"、"tie"、"left"、"right"
    "shard_id": 0,
}
```

解析器还接受常见别名：

- 投票身份：`vote_id`, `comparison_id`, `comparison_uuid`, `vote_uuid`, `ballot_id`, `id`
- 左侧模型：`left_model`, `model_left`, `presented_left`, `left_id`, `left`, `model_a`, `model_1`, `first_model`, `prompt_a`
- 右侧模型：`right_model`, `model_right`, `presented_right`, `right_id`, `right`, `model_b`, `model_2`, `second_model`, `prompt_b`
- 结果：`outcome`, `result`, `choice`, `selected`, `winner`, `vote`, `decision`, `preferred`, `label`
- 布尔结果：`is_tie/tie/draw`、`left_wins/a_wins`、`right_wins/b_wins`
- 模型引用可以是字符串、整数或 `{"id": "..."}`、带 `model_id` 属性的对象

### 紧凑元组形式

高性能基准使用：

```text
(vote_id, left_model, right_model, outcome)
```

其中 `outcome` 可以是 `"tie"`、任一侧模型 ID，或 `left/right` 槽位标记。长度为 3 的元组按 `(left_model, right_model, outcome)` 处理。

## 统计口径

对规范化模型对 `(L, H)`，去重后维护：

- `low_wins`：规范低 ID 模型获胜数
- `high_wins`：规范高 ID 模型获胜数
- `ties`：真实平局数
- `total = low_wins + high_wins + ties`
- `decisive_total = low_wins + high_wins`

报告同时给出三种胜率，避免把平局和失败混为一谈：

| 字段 | 公式 | 用途 |
| --- | --- | --- |
| `win_rate` | `wins / total` | 严格胜率，平局不计胜 |
| `decisive_win_rate` | `wins / (wins + losses)` | 仅在非平局比较中的胜率 |
| `tie_adjusted_win_rate` | `(wins + 0.5 * ties) / total` | 平局各记半胜的偏好分 |

主置信区间是 95% Wilson score interval。端点在最终汇总时用 60 位 Decimal 和高精度正态分位数计算，再转换为 float；流式整数计数和整批参考调用同一统计函数，因此不存在增量浮点累积漂移。支持 `0.90`、`0.95`、`0.99`。

平局-only 模型对的严格胜率为 `0`，Wilson 区间仍有限；`decisive_win_rate` 和对应区间为 `null`，状态为 `tie_only`。没有记录的模型对不会被创建。

默认全局排序按 `tie_adjusted_score` 降序，随后依次比较 `decisive_win_rate`、严格胜率、胜场数、比较数和模型 ID，保证总排序确定。可通过 `EvaluatorConfig(ranking_basis=...)` 选择 `strict_win`、`decisive_win` 或 `position_balanced`。

## 位置偏置

每个模型对额外维护六个方向计数，区分“规范低 ID 在左”和“规范高 ID 在左”两种呈现方向。报告提供：

- 两种呈现方向各自的胜/负/平计数
- 全局左槽被选中次数和 `left_selection_rate`
- 每对在两种方向都有样本时的方向平衡胜率
- `orientation_balanced_low_tie_adjusted_score`

规范计数和排序不依赖槽位标签。槽位选择率本身是位置诊断；交换物理呈现顺序后，左右诊断标签会随实验布局变化，但模型身份和规范统计不变。

## 明确状态

顶层 `status` 与 `flags` 分开表达主状态和并存问题：

| 状态码 | 触发条件 |
| --- | --- |
| `empty` | 没有输入记录 |
| `ok` | 至少有一个有效比较 |
| `all_ties` | 所有有效选票都是平局，没有决定性胜负 |
| `all_missing_one_side` | 每条记录都恰好缺少一个模型侧 |
| `all_missing_both_sides` | 每条记录两侧都缺失 |
| `all_invalid` | 有记录但没有任何可计算比较 |

`flags` 还会标记 `tie_samples_present`、`duplicate_votes_detected`、`missing_one_side_records`、`invalid_outcome_records` 等。所有 JSON 数值均为有限数；无法计算的条件区间使用 `null`，不会输出 `NaN` 或 `Infinity`。

## 分片和延迟汇总

```python
from pair_preference import EvaluatorConfig, evaluate_shards

config = EvaluatorConfig(confidence=0.95)
report = evaluate_shards([shard_a, shard_b, shard_c], config)
```

`evaluate_shards` 使用调用级共享投票键集合处理跨分片重复，并把各分片的固定对计数块合并。分片顺序和分片内记录顺序不影响规范结果。也可以先用 `process_shard` 得到分片结果，再用 `merge_batch_results` 按任意到达顺序合并。

## API

```python
from pair_preference import EvaluatorConfig, analyze_records, evaluate_records, exact_batch_reference

config = EvaluatorConfig(confidence=0.95, ranking_basis="tie_adjusted")
result = analyze_records(records, config)
report = result.report
reference = exact_batch_reference(records, config)

print(report.status)
print(report.pair_map[("model-a", "model-b")]["low_win_rate"])
print(report.ranking)
print(result.accumulator.state_summary())
```

`EvaluationReport.to_dict()` 可直接 JSON 序列化，`to_json(sort_keys=True)` 用于复跑比对。

## 验证与性能

- `tests/test_pair_preference.py`：11 个 unittest 场景，覆盖特殊状态、重复、缺失、交换顺序、紧凑元组与字典路径、乱序分片、复跑、状态增长、90 组随机 Decimal 对拍和 CLI。
- `acceptance.py`：7 项端到端门禁，包含编译、单元测试、特殊状态、顺序/分片/复跑、80 组随机高精度对拍、状态边界和 200 万比较性能。
- 最近一次 `artifacts/acceptance-report.json` 中，200 万条记录含 20 万条重复投票、64 个模型和 2016 个可能模型对，7 轮摄入中位吞吐约 `2.032M comparisons/s`；共享机器负载会使个别轮次明显波动，完整七轮速率保存在报告中，验收以中位数和退出码为准。
- 性能计时只包含记录解析、去重和成对计数；确定性 workload 物化和最终 60 位 Decimal 报告构建单独计量，符合“允许延迟汇总”的边界。共享机器上的其他评测进程会造成波动，验收以多轮中位数和退出码为准。

## 目录

```text
pair_preference/model.py       配置、状态码、Ballot/PairState/Report 模型
pair_preference/normalize.py   别名解析、模型身份规范化和结果映射
pair_preference/fastpath.py    规范字典/紧凑元组的低开销计数路径
pair_preference/aggregator.py  O(活跃模型对) 累加器、Wilson 统计和报告构建
pair_preference/statistics.py  60 位 Decimal Wilson 区间
pair_preference/reference.py   独立高精度整批参考
pair_preference/pipeline.py    批处理、分片、合并和 JSONL 入口
pair_preference/benchmark.py   确定性吞吐与状态规模基准
pair_preference/cli.py         evaluate/benchmark 命令行
tests/                         unittest 正确性套件
acceptance.py                  一键验收和 JSON 报告
run_all_tests.sh               编译、单元测试和验收入口
examples/quickstart.py         最小示例
artifacts/                     测试日志、验收和基准报告
```
