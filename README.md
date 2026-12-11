# bayes-factor-stream

零运行时第三方依赖的 Python 3.10+ 流式贝叶斯因子组件。它对两个二元计数组建立共轭 Beta-Binomial 模型，热路径只维护四个不截断的整数计数、更新数和缺失数，不保存证据历史。结果层计算对数证据差、方向、有效样本量和 Beta  credible interval，并提供分片计数合并与高精度差分验收。

## 模型和方向约定

设 A、B 两组分别有成功数 `x_A,x_B` 和失败数 `y_A,y_B`。默认 `prior_scale=1` 表示总先验样本量为 1 的 Jeffreys 先验，即两组和合并模型都使用 `Beta(0.5, 0.5)`。也可以把 `prior_scale` 理解为 `alpha+beta`，默认先验均值为 `0.5`，因此 `alpha=beta=prior_scale/2`。

比较两个假设：

- H1：A、B 两组拥有独立比率，后验参数分别为 `(x_A+alpha, y_A+beta)` 和 `(x_B+alpha, y_B+beta)`。
- H0：两组共享一个比率，合并计数为 `(x_A+x_B, y_A+y_B)`，后验参数为 `(x_A+x_B+alpha, y_A+y_B+beta)`。

对数证据差定义为

```text
log_evidence_difference =
  log B(x_A+alpha, y_A+beta)
+ log B(x_B+alpha, y_B+beta)
- log B(x_A+x_B+alpha, y_A+y_B+beta)
- log B(alpha, beta)
```

它就是 `log BF(H1:H0)`。正值表示数据更支持两组比率不同，负值表示更支持共同比率，精确为零或处于数值舍入地板时报告 `tie`。组标签交换不会改变该值，因为公式对 A、B 对称。

某一组没有任何试验时，该组的归一化先验边际似然为 1，H1 与 H0 的证据差严格为 0。缺失记录只增加 `missing_updates`，不改变四个计数。

## 快速使用

```python
from bayes_factor import BayesFactorTracker

tracker = BayesFactorTracker(prior_scale="1e-300", credible_level=0.95)

tracker.update("A", 1)
tracker.update("A", 0)
tracker.update("control", True)
tracker.update("treatment", "yes")
tracker.update_many([
    ("B", 0),
    {"group": "A", "outcome": "success"},
    {"group_id": "B", "converted": False},
    None,
    {"missing": True},
])

report = tracker.result()
print(report.direction)
print(report.log_evidence_difference_decimal)
print(report.effective_sample_sizes)
print(report.intervals["A"].lower, report.intervals["A"].upper)
print(json_dumps := report.to_dict())
```

`prior_scale` 接受十进制字符串、整数、`Decimal` 或普通 float。字符串和 `Decimal` 会按原十进制值进入高精度计算，不会被先裁剪到固定概率或尺度地板。显式传入 `prior_alpha` 和 `prior_beta` 时使用自定义 Beta 先验，例如均匀先验 `Beta(1,1)`。

## 输入记录

`update_many` 支持以下形态：

| 形态 | 含义 |
| --- | --- |
| `("A", 1)`、`({"group": "B", "outcome": 0})` | 单条二元证据 |
| `{"arm": "control", "converted": true}` | 常见 A/B 字段别名 |
| `{"group_id": "treatment", "y": "yes"}` | 字符串成败值 |
| `{"group": "A", "successes": 12, "failures": 8}` | 聚合计数块 |
| `None`、`{"missing": true}`、`{"observed": false}` | 缺失观测，只计数 |
| `ShardSummary` 或 `CountState` | 直接合并分片计数 |
| JSON 对象字符串 | CLI/JSONL 风格记录 |

组别名包括 `A/a/arm_a/group_a/control/baseline` 和 `B/b/arm_b/group_b/treatment/experiment/variant`，也接受规范索引 `0/1` 以及常见编号 `1/2`。结果中的区间默认是各组后验比率的等尾 95% Beta 可信区间，同时给出共同比率区间。

## 分片合并

每个分片用 `BayesFactorTracker.summary(shard_id)` 生成不可变 `ShardSummary`，其中只有四个计数、更新数、缺失数和可选 ID。合并只做整数加法：

```python
from bayes_factor import merge_shards

merged = merge_shards(
    [shard_b.summary("b"), empty_shard.summary("empty"), shard_a.summary("a")],
    prior_scale="1",
)
```

乱序分片、空分片和重复排列得到相同计数与对数证据差。合并过程不计算 `log(evidence_a) - log(evidence_b)`，因此不会出现 `inf - inf`。重放同一个分片会按调用方传入的摘要再次累加；需要幂等去重时应由分片编排层保证同一逻辑分片只传入一次。

## 数值边界

- 计数使用 Python 任意精度整数，不转换为 32 位或 64 位后截断。验收覆盖 `2**64-1` 和 `10**100`。
- 结果层使用标准库 `Decimal`、Chudnovsky π 和自适应精度 Stirling/递推 log-Gamma，避免直接对极大计数调用 `math.gamma` 后溢出。
- 普通结果同时提供 float64 字段和 `*_decimal` 高精度字符串。极端尺度下低于 float64 可表示范围的方向仍由 Decimal 符号决定。
- 对代数上应为零的比较，报告会在舍入地板附近提高精度复核，避免把 `1e-200` 量级的 Decimal 舍入残差误判成方向。
- Beta 分位数使用稳定的正则化不完全 Beta 连分式和二分；大参数自动切换到 Cornish-Fisher 展开。验收用 mpmath 独立参考核对普通区间。
- 热更新路径只做整数自增。公开 `update` 在当前共享容器上的 100 万次基准中位约 `5.2–5.3M` 次/秒，规范 `update_index` 路径约 `8.0M` 次/秒，均高于题面 `1M` 次/秒门槛。

## 命令行

```bash
python3 -m bayes_factor calc \
  --input examples/evidence.jsonl \
  --prior-scale 1 \
  --credible-level 0.95 \
  --output artifacts/example-report.json

python3 -m bayes_factor benchmark --n 1000000 --reps 5 \
  --gate 1000000 --output artifacts/benchmark-report.json
```

## 验证

一键运行单元测试、134 项差分/边界/区间/CLI/性能检查和性能基准：

```bash
./run_checks.sh
```

也可以分步运行：

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
HOME=/home/hj PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages python3 acceptance.py
python3 -m bayes_factor benchmark --n 1000000 --reps 5
```

最近一次完整验收结果为 **134/134 checks passed**，报告写入 `artifacts/acceptance-report.json`，日志写入 `artifacts/acceptance-run.log`，基准写入 `artifacts/benchmark-report.json`。`acceptance.py` 使用 mpmath 作为独立高精度 oracle；生产包本身不依赖 mpmath、NumPy 或 SciPy。

## 目录

```text
bayes_factor/
  prior.py        # 先验尺度和 Beta 参数契约
  state.py        # 固定计数状态、ShardSummary、计数合并
  records.py      # 多种证据记录解析
  precision.py    # Decimal 高精度 log-Gamma/Beta
  decimal_pi.py  # Chudnovsky π
  mathcore.py     # LBF、Beta CDF/分位数和区间
  tracker.py      # 流式 tracker 与报告
  reference.py    # mpmath 参考数据和固定数据集
  benchmark.py    # 吞吐基准
  cli.py          # JSONL 计算和基准命令
tests/            # unittest 边界与语义测试
acceptance.py     # 134 项端到端差分验收
examples/         # JSONL 输入样例
run_checks.sh     # 一键验证入口
```
