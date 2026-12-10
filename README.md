# 分布无关容差区间

这是一个零第三方依赖的 Python 标准库实现，用于从任意可排序数值样本计算精确的分布无关容差区间。实现不依赖正态或其他连续分布假设，不插值分位数，不删除极值，也不拆分重复边界值。

## 语义与阶次规则

设有效样本数为 `n`，升序排列后的完整多重集为

```text
x_(1) <= x_(2) <= ... <= x_(n)
```

题目给出的是固定覆盖目标 `p`，没有给出置信水平，因此默认模式把 `p` 解释为确定性的阶次覆盖目标。默认规则为对称尾部偏移

```text
k = floor((1 - p) * n / 2)
lower_rank = k + 1
upper_rank = n - k
lower = x_(lower_rank)
upper = x_(upper_rank)
```

`k` 使用覆盖目标的精确十进制解释。例如 `coverage="0.9"`、`n=100` 时 `k=5`，返回第 6 和第 95 阶值，即 `list(range(100))` 上的 `5` 与 `94`。

另一个确定性规则 `central_count` 保留 `m=ceil(p*n)` 个中心阶次。奇数个剩余位置固定分配给上尾，因此结果只依赖样本多重集，不依赖输入顺序。

### 并列值

每个不同取值维护精确整数计数。目标阶次落入某个并列组时，端点取该组的数值，结果同时记录

- 目标阶次 `target_rank`
- 并列组的起止秩 `group_start_rank` 和 `group_end_rank`
- 并列数量 `tie_count`
- 包含完整边界并列组后的 `included_count`

例如排序后为 `[7,7,7,7,8,9,9,9]`，`p=0.75` 的目标秩是 2 和 7。下界值为 `7`，对应完整秩组 `1..4`，上界值为 `9`，对应完整秩组 `6..8`。区间 `[7,9]` 保留全部 8 个样本。

这种规则不会把相等的边界成员人为拆成“第几个副本”，也不会用线性插值制造连续分布端点。

### 空样本和极小样本

- 空样本返回 `status="empty"`，上下界为 `None`，不会沿用上一次结果。
- 单样本返回退化区间 `[x, x]`，两个目标秩均为 1。
- 全部相同的样本返回同一个值，并报告完整并列组计数。
- `+inf` 和 `-inf` 是可排序尾部值，会保留在排序和阶次计算中。
- `NaN` 无法排序，默认在累加时抛出 `ToleranceIntervalError`。CLI 使用 `on_invalid="ignore"` 并在报告中记录 `invalid_count`。

### 标准 `(coverage, confidence)` 容差模式

如果需要教科书式的分布无关容差保证，可以传入 `confidence`。双侧对称阶次区间 `[X_(r), X_(n-r+1)]` 的覆盖置信度由精确 Beta/二项尾给出

```text
gamma(r) = I_(1-p)(2r, n - 2r + 1)
         = sum_{j=2r}^{n} C(n,j) (1-p)^j p^(n-j)
```

实现用高精度正则化不完全 Beta 搜索满足 `gamma(r) >= confidence` 的最大 `r`，即最窄的可行阶次区间。小样本即使使用 `[min(x), max(x)]` 也达不到目标置信度时，仍返回最宽区间并设置 `feasible=false` 和警告，不伪造保证。

例如 `p=0.95`、`gamma=0.95` 时，双侧全范围在 `n=92` 仍不可行，在 `n=93` 刚好达到 `0.950024...`。

## Python API

```python
from tolerance_interval import tolerance_interval

values = [10, -3, 10, 0, 7, 7, 100, -100, 7, 2, 2, 10]
result = tolerance_interval(values, "0.95")

print(result.lower, result.upper)
print(result.lower_rank, result.upper_rank)
print(result.lower_boundary.group_start_rank,
      result.lower_boundary.group_end_rank)

lower, upper = result  # 也可以直接解包
```

需要标准置信模式时

```python
result = tolerance_interval(
    values,
    coverage=0.95,
    confidence=0.95,
)
```

### 流式和分片

`ToleranceAccumulator` 的核心状态是 `{distinct_value: count}`，状态规模随不同取值数 `D` 增长，不保存原始样本列表。

```python
from tolerance_interval import ToleranceAccumulator

acc = ToleranceAccumulator("0.95")
for shard in shards:
    acc.add_many(shard)

other = ToleranceAccumulator("0.95")
other.add_many(another_shard)
acc.merge(other)

result = acc.result()
```

频率计数合并是结合且可交换的。任意分片顺序、批大小和输入排列都得到同一个最终排序参考结果。

## CLI

JSONL 每行可以是裸数值，也可以是 `{"value": x}` 或包含 `x`、`sample`、`data`、`y` 字段的对象。

```bash
python3 -m tolerance_interval.cli estimate \
  --input samples.jsonl \
  --coverage 0.95 \
  --output artifacts/tolerance-report.json
```

CSV 支持单列无表头或包含 `value`、`x`、`sample`、`data` 表头。多个 `--input` 会进入同一个累加器，可直接处理分片

```bash
python3 -m tolerance_interval.cli estimate \
  --input shard-001.csv \
  --input shard-002.jsonl \
  --coverage 0.9 \
  --rule symmetric_offsets
```

百万条性能基准

```bash
python3 -m tolerance_interval.cli bench \
  --records 1000000 \
  --rounds 3 \
  --output artifacts/benchmark-report.json
```

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 acceptance.py
```

`acceptance.py` 只使用 Python 标准库，会执行

- 12 个单元测试
- 300 组随机样本、两种阶次规则与独立全量排序参考的逐端点和逐秩比较
- 重复并列组、空样本、单样本、常量样本、无穷尾部和极端值检查
- 30 种输入排列的结果一致性
- 整数仿射变换和负比例反转后的端点关系
- 多分片频率合并与整批结果的字典级一致性
- Beta 函数与整数二项尾在小样本上的一致性
- CLI JSONL、CSV、多输入和空文件端到端检查
- 5 轮 100 万条性能门限

最近一次完整验收写入 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)，独立 CLI 基准写入 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)。在当前共享机器上，百万条随机不同值的验收中位 ingestion 约为 `4.55e6` 条/秒，包含不同值排序和两端阶次定位的端到端中位约为 `2.57e6` 条/秒；五轮最低 ingestion 仍约为 `3.59e6` 条/秒。独立三轮 CLI 基准的 ingestion 中位约为 `5.44e6` 条/秒，端到端约为 `2.97e6` 条/秒，均高于 `1e6` 条/秒门限。

## 目录

- `tolerance_interval/core.py`：频率累加器、精确阶次选择、并列组和结果模型
- `tolerance_interval/beta.py`：精确置信模式使用的正则化不完全 Beta
- `tolerance_interval/cli.py`：JSONL/CSV/JSON 输入、报告和基准命令
- `tests/test_tolerance.py`：单元与随机精确对照测试
- `acceptance.py`：端到端验收和性能门限
