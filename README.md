# asymmetric-bayes

零第三方运行时依赖的 Python 3.10+ 非对称代价贝叶斯决策器。它维护二元假设
`H0/H1` 下的流式证据、预期代价和动作切换点，支持极端先验、代价反转、缺失
观测、证据幂等和分片合并。数值路径不保存证据值，状态大小不随已处理的数值
证据历史增长。

## 决策口径

代价矩阵固定为两行动作、两列假设：

```text
                  H0          H1
A0 decide_h0    C[0][0]     C[0][1]
A1 decide_h1    C[1][0]     C[1][1]
```

默认矩阵是 `[[0, 3], [7, 0]]`。四个代价全部保留并参与计算，不假设正确动作
代价为零，也不假设两个错误代价的大小顺序。

令 `p = P(H1 | evidence)`、`z = log(p / (1-p))`，每条观测贡献
`llr = log(P(e | H1) / P(e | H0))`：

```text
z = prior_log_odds + sum(llr)
E0 = (1-p) C[0][0] + p C[0][1]
E1 = (1-p) C[1][0] + p C[1][1]
```

动作是预期代价最小者。定义
`d0 = C[1][0] - C[0][0]`、`d1 = C[0][1] - C[1][1]`，内部切换点为：

```text
p* = d0 / (d0 + d1)
z* = log(d0 / d1)
evidence_log_odds* = z* - prior_log_odds
```

`d0 == 0`、`d1 == 0`、两个差分同号或异号、动作恒支配、以及两行动作代价
完全相同时，切换点状态会显式报告，不会被近似成普通内部边界。

精确落在一个动作/预期代价共同边界时，使用构造时声明的 `tie_order`。默认
顺序为 `("decide_h0", "decide_h1")`，因此默认选择 `decide_h0`；传入相反顺序
即可选择 `decide_h1`。结果中的 `tie`、`tie_order`、`switch.tie_action`
记录实际规则。

## 快速使用

```python
from asymmetric_bayes import AsymmetricBayesianDecision

decision = AsymmetricBayesianDecision(
    costs=((0.0, 3.0), (7.0, 0.0)),
    prior="0.37",
    tie_order=("decide_h0", "decide_h1"),
)

decision.update_many([
    {"evidence_id": "e1", "llr": 0.22},
    None,                                  # 缺失观测
    {"evidence_id": "e2", "likelihoods": [0.8, 0.35]},
    {"evidence_id": "e1", "llr": 999.0},   # 同一 ID 的重复投递被忽略
])

result = decision.result()
print(result.action)
print(result.expected_cost)
print(result.expected_costs)
print(result.switch.to_dict())
```

命令行读取 JSONL：

```bash
python3 -m asymmetric_bayes decide \
  --config examples/config.json \
  --input examples/evidence.jsonl \
  --output artifacts/report.json
```

## 输入与状态

| 输入形态 | 含义 |
| --- | --- |
| `0.25`、`"0.25"` | 标量 LLR |
| `(0.0, 0.25)` | `(log P(e|H0), log P(e|H1))` |
| `{"llr": 0.25}` | 显式 LLR |
| `{"log_likelihoods": [l0, l1]}` | 两个假设的对数似然 |
| `{"likelihoods": [p0, p1]}` | 非负原始似然 |
| `None`、`{"missing": true}`、`{"observed": false}` | 缺失观测，不改变后验 |
| `{"evidence_id": "e1", "llr": ...}` | 带身份证据，首次生效，重复投递只计数 |

没有 `evidence_id` 的重复数值代表不同独立观测，会各更新一次。启用证据 ID
去重时会保留一个仅含身份的集合；数值历史、记录对象和似然文本均不保留。
`EvidenceAccumulator` 的数值证据热状态只有累加值、补偿项和计数器。
需要严格固定内存时使用 `deduplicate_evidence_ids=False` 或 `update_llrs()`；
此模式下按调用方顺序处理，不保存任何身份账本。

## 分片合并

每个分片只产出固定大小的 `ShardSummary`：

```python
from asymmetric_bayes import EvidenceAccumulator, merge_shards

shard = EvidenceAccumulator(deduplicate_ids=False)
shard.update_many(records)
summary = shard.summary("shard-a")

merged = merge_shards(
    [summary_b, summary_a],       # 分片顺序无关
    costs=((0, 3), (7, 0)),
    prior="0.5",
)
```

分片 LLR 使用 `math.fsum` 汇总；乱序输入得到相同的最终动作、预期代价和
状态。显式 `shard_id` 默认按首次出现去重，重放同一分片只计一次；
`strict_duplicate_shards=True` 时直接抛出 `DuplicateShardError`。

## 数值与平局

- 先验支持概率字符串、`Decimal`、标量赔率、`(H0 权重, H1 权重)` 和直接
  对数赔率。例如 `prior="1e-300"`、`prior_odds=(1, 10**300)` 不会被裁剪。
- 后验使用分支指数和归一化，极端对数赔率不会经过不稳定的
  `log(p/(1-p))` 反算。
- 两个预期代价都返回，并用 `math.fsum` 计算；验收同时检查动作、所选动作
  预期代价和完整代价向量。
- 精确平局先检查动作边界，再由 `tie_order` 决定；同一输入重复运行结果稳定。
- `BinaryCosts.transform(scale=..., offset=..., state_offsets=...)` 实现
  `C'[a,h] = scale*C[a,h] + offset + state_offsets[h]`。任意正尺度和按假设列
  的公共偏移保持动作不变。
- 非法矩阵形状、NaN、非有限代价、错误 tie order 和非法证据均抛出明确异常。

## 验证

```bash
./run_checks.sh
```

等价分步命令：

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 acceptance.py
python3 -m asymmetric_bayes.benchmark --check --n 5000000 --reps 5
```

`acceptance.py` 使用独立 `Decimal` 参考实现比较固定顺序 24,000 条数据、
120 组随机代价/先验/证据、极端先验、代价反转、精确平局、缺失观测、
证据 ID 幂等、分片排列/重放、统一变换和 CLI。报告写入
`artifacts/acceptance-report.json`。

性能闸门要求：

- 批量标量 LLR 内核中位数至少 5,000,000 条/秒。
- 公开 `update_many(list)` 路径中位数至少 5,000,000 条/秒。
- 单条 `update` 探针中位数至少 5,000,000 条/秒。

基准使用 Kahan 补偿累加；列表热路径使用 `math.fsum` 一次汇总，仍只更新
固定大小的状态。最终报告写入 `artifacts/benchmark-report.json`。

## 目录

```text
asymmetric_bayes/
  costs.py       # 2x2 代价、切换点、tie order、统一变换
  evidence.py    # 多种证据记录解析
  decision.py    # 固定状态累加器、决策结果、分片合并
  reference.py   # Decimal 固定顺序参考实现
  benchmark.py   # 500 万条吞吐闸门
  cli.py         # JSONL 命令行
tests/           # 单元与边界测试
acceptance.py    # 端到端差分验收
examples/        # 配置与 JSONL 示例
run_checks.sh    # 测试 + 验收 + 性能闸门
```
