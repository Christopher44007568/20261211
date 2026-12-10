# ranking-metrics-eval

推荐模型排序评估的从零实现，提供 NDCG 与 HitRate 的精确聚合、乱序分片合并、重复候选去重、同分身份排序、缺失相关度处理和空用户状态。仓库包含零第三方运行时依赖的 Python 精确实现、独立参考实现、15 个 unittest 方法、随机差分测试，以及一个通过同一套语义对拍的 C++17 高性能内核。

最新一键验收在本机通过 **6/6 项检查**，报告位于 [`artifacts/acceptance-report.json`](artifacts/acceptance-report.json)。测试共运行 15 个测试方法，其中随机矩阵覆盖 80 组 Python 分片对拍和 20 组原生内核对拍。

## 一键复现

```bash
bash run_all_tests.sh
```

也可以分开运行。

```bash
./build.sh
python3 -m unittest discover -s tests -v
python3 acceptance.py
./build/ranking_native_bench --candidates 1000000 --users 20000 --rounds 7
```

`acceptance.py` 会构建原生内核、运行全部测试、检查题目中的陷阱、验证状态增长和原生/Python 一致性，并执行百万候选性能闸门。成功时退出码为 0，JSON 报告写入 `artifacts/acceptance-report.json`。

## 题面约束对应的实现

| 要求 | 实现与验证 |
| --- | --- |
| 从零实现 NDCG 与命中率 | [`ranking_metrics/core.py`](ranking_metrics/core.py) 直接计算 DCG、IDCG、NDCG 和 HitRate，不依赖 sklearn、NumPy 或第三方指标库。 |
| 空用户 | 可通过 `empty_users`、`RankingAggregator.declare_user()` 或分组 JSON 显式声明。默认按 0 分计入宏平均，也可用 `empty_user_policy="exclude"` 返回 `null` 并移出有效样本数。 |
| 重复候选 | 候选身份固定为 `(user_id, candidate_id)`。同一身份的多次观测只保留一个排序项，`occurrences` 只用于统计重复行数，不会二次计算增益。 |
| 用户重复提交 | 同一批记录重复加入或两个分片包含相同身份时，聚合器和 `merge()` 都合并到同一个身份状态。测试会重放整份分片并比较完整报告。 |
| 并列分数 | 规范排序键为 `(score 降序, candidate_id 升序)`。分数相同的不同身份仍分别保留 `rank`、`candidate_id`、`score`、`relevance` 和 `gain`。 |
| 缺失相关度 | `relevance=None` 或空字符串表示缺失，增益按 0 处理，但候选仍留在原排序位置并参与折扣。 |
| 乱序分片 | 每个用户的候选先进入身份键状态，结算时统一规范排序。分片到达顺序、分片切分和用户遍历顺序都不改变逐用户指标与全局均值。 |
| 完整候选，不截断尾部 | 默认 `k=None`，计算完整列表。低分数尾部相关项仍进入 DCG 和 IDCG。只有显式传入正整数 `k` 时才计算标准 `NDCG@k` 与 `HitRate@k`，此时 IDCG 也取全量相关度排序后的前 `k` 个理想增益。 |
| 每秒 100 万候选 | C++17 内核在 1,000,000 条乱序候选、20,000 个用户、每用户 50 个候选的负载上，最终验收使用 7 轮并取中位数，端到端中位吞吐为 **1,610,799 candidates/s**。计时包含去重、规范排序、指标计算和 JSON 结算。更新阶段中位为 **2,352,458 candidates/s**。共享机器上逐轮会有调度波动，性能闸门按中位数判定。 |
| 状态只随活跃用户增长 | 状态按用户和候选身份稀疏保存。1,000 个用户、100,000 个唯一候选被重复提交六次后，状态仍为 1,000 个用户和 100,000 个候选，观测总数为 600,000，重复观测为 500,000。 |

性能数字来自当前共享 WSL2 环境，Python 3.12.3、g++ 13.3.0、Ubuntu 24.04、AMD Ryzen 7 9700X。共享机器负载会造成波动，验收使用五轮中位数并要求性能检查通过。

## 指标口径

对每个用户，先按规范顺序得到候选序列 `c_1,...,c_n`。默认增益为标准分级相关指数增益。

```text
gain_i = 2^relevance_i - 1     # relevance 缺失时为 0
DCG    = Σ gain_i / log2(i + 1)
IDCG   = Σ ideal_gain_i / log2(i + 1)，其中 ideal_gain 按增益降序
NDCG   = DCG / IDCG；IDCG 为 0 时按 zero_ideal_ndcg=0 返回
HitRate = 前 k 个位置中是否存在 gain > 0
```

`RankingConfig(gain_policy="linear")` 可改用 `gain=relevance`。二值相关度 `0/1` 下，指数增益和线性增益相同。

全局指标是用户级宏平均。`effective_user_count` 是参与全局均值的用户数，`mean_ndcg` 和 `mean_hit_rate` 使用 `math.fsum` 求和后除以该计数。报告同时返回 `user_count`、`empty_user_count`、`unique_candidates`、`total_observations` 和 `duplicate_observations`，因此“有效样本数”和候选级计数可以分开核对。

同分候选使用候选 ID 的确定性全序。整数 ID 按数值排序，字符串和字节按字典序，其他可哈希身份使用稳定表示和类型标签。这个规则使分片重排、用户换序和重复运行得到完全相同的身份顺序。

## Python API

```python
from ranking_metrics import RankingAggregator, RankingConfig, evaluate_records

records = [
    {"user_id": "u1", "candidate_id": "a", "score": 0.92, "relevance": 1},
    {"user_id": "u1", "candidate_id": "b", "score": 0.81, "relevance": 0},
    {"user_id": "u1", "candidate_id": "c", "score": 0.81, "relevance": 2},
    {"user_id": "u2", "candidate_id": "tail", "score": 0.05, "relevance": 1},
]

report = evaluate_records(records, RankingConfig(k=None, gain_policy="exponential"))
print(report.mean_ndcg, report.mean_hit_rate, report.effective_user_count)

aggregator = RankingAggregator(RankingConfig())
aggregator.add_many(shard_a)
aggregator.add_shard(shard_b)
aggregator.declare_user("empty-user")
result = aggregator.finalize(include_ranking=True)

for user_id, metric in result.user_metrics.items():
    print(user_id, metric.ndcg, metric.hit_rate, metric.unique_candidate_count)
```

记录也支持 `(user_id, candidate_id, score[, relevance])` 元组、带属性对象，以及 `uid/user`、`item_id/doc_id`、`model_score/logit`、`label/grade` 等常见字段别名。分组输入可直接使用 `evaluate_user_groups({"u1": [("a", 0.9, 1)], "empty": []})`，空列表会作为显式空用户保留。

## 命令行

读取多个 JSONL、JSON、CSV 或 TSV 分片。

```bash
python3 -m ranking_metrics shard-1.jsonl shard-2.csv --output artifacts/report.json
python3 -m ranking_metrics shard-1.jsonl shard-2.jsonl --include-ranking
printf '%s\n' \
  '{"user_id":"u","candidate_id":"a","score":0.9,"relevance":1}' \
  '{"user_id":"u","candidate_id":"b","score":0.8,"relevance":0}' \
  | python3 -m ranking_metrics --gain linear
```

常用参数包括 `--k`、`--gain exponential|linear`、`--empty-user-policy include_zero|exclude`、`--duplicate-conflict ignore|error|canonical` 和 `--include-ranking`。

## 原生高性能内核

[`native/ranking_core.cpp`](native/ranking_core.cpp) 实现独立的 C++17 哈希状态、身份排序、指标计算和 JSON 结算，并通过 [`native/ranking_core.h`](native/ranking_core.h) 暴露稳定 C ABI。[`ranking_metrics/native.py`](ranking_metrics/native.py) 提供 ctypes 封装和一致性测试。

```bash
make native
./build/ranking_native_bench --candidates 1000000 --users 20000 --rounds 7
```

原生内核与 Python 实现共享相同的排序和公式契约。`tests/test_native_parity.py` 会在库已构建时自动运行陷阱用例和 20 组随机配置对拍；`acceptance.py` 还会执行一次进程内原生/Python 均值与计数核对。

## 目录

```text
ranking_metrics/core.py          精确排序、指标公式、报告和一次性评估
ranking_metrics/aggregator.py   有状态分片聚合、去重和合并
ranking_metrics/reference.py     独立朴素参考实现
ranking_metrics/io.py           JSONL/JSON/CSV/TSV 分片读取
ranking_metrics/cli.py          命令行入口
ranking_metrics/native.py       C++ 内核 ctypes 绑定
ranking_metrics/benchmark.py    Python 工作负载生成与基准
native/ranking_core.cpp         C++17 聚合内核和 C ABI
native/bench_native.cpp          百万候选原生基准
tests/                          15 个 unittest 方法和随机差分测试
examples/demo.py                分片、重复提交和空用户演示
acceptance.py                    一键验收并写 JSON 报告
build.sh / Makefile              构建原生库和基准
```

## 验证边界

随机测试使用固定种子，覆盖不同用户数、候选数、`k`、增益策略、空用户策略、分数并列、缺失相关度、重复行、分片数和逆序分片。测试不仅比较全局均值，还逐用户比较 NDCG、HitRate、唯一候选数和重复计数。

默认 tie-break 是候选 ID 的确定性全序。整数 ID 按数值排序，字符串和字节按字典序，其他可哈希身份使用稳定表示和类型标签。题面没有指定同分时的额外规则，而输入又必须支持乱序分片，因此这个规则保证结果只由数据和配置决定，不依赖到达顺序。
