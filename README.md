# 竞争风险累计发生率组件

`competing-risk-cif` 是一个从零实现的 Python 竞争风险累计发生率（CIF）组件。它使用稀疏流式计数和 Aalen-Johansen 递推，覆盖多种事件类型、删失、同时点事件、空类型、类型零和分块合并。运行时只依赖 Python 标准库，要求 Python 3.10 及以上。

## 快速使用

```python
from competing_risks import CompetingRiskAccumulator, compute_cif

records = [
    (1, "cardiovascular"),
    (1, "cancer"),
    (1, 0),          # 默认把 0 识别为删失代码
    (2, "cancer"),
    (2, "cardiovascular"),
    (3, None),       # 空类型默认按删失处理
    (4, "cardiovascular"),
]

report = compute_cif(records)

print(report.times)
print(report.curve("cancer").values)
print(report.overall_risk)
print(report.conservation)
print(report.curve(0).status)   # censored_type，不会触发零除
```

需要流式或分块处理时使用累加器。

```python
acc = CompetingRiskAccumulator()
acc.update(chunk_1)
acc.update_chunks([chunk_2, chunk_3])
acc.merge(other_accumulator)
report = acc.result()
```

`update` 返回累加器自身，因此可以链式调用。`merge` 按 `(时间, 类型)` 计数相加，分片顺序、批次大小和输入顺序都不影响最终曲线。

## 输入格式

支持以下记录形式。

### 二元组

```python
(time, event_type)
```

默认删失标签包括 `0`、`"0"`、`None`、`""`、`"censor"`、`"censored"`、`"censoring"`、`"lost"` 和 `"withdrawn"`。其他标签都是竞争事件原因。组件不会仅凭单字母 `"C"` 猜测删失，因为它也常被用作事件类别。如果上游用 `"C"` 表示删失，可以通过 `censor_labels={"C"}` 显式声明，或在记录中提供 `censored=True`。

### 带显式事件标志的三元组

```python
(time, event_type, observed)
```

第三项为真表示事件，为假表示删失。支持 `True/False`、`1/0` 以及 `"event"`、`"censored"` 等文本。显式标志优先于类型标签。

### 字典记录

组件自动识别常见字段名，包括 `time`、`t`、`event_time`、`event_type`、`cause`、`cause_type`、`type`、`kind`、`event`、`observed`、`event_observed`、`censored`、`censor`、`status` 以及对应的中文别名。

```python
{"time": 12, "event_type": "cancer", "observed": True}
{"time": 12, "cause": "cardiovascular", "censored": False}
{"time": 18, "type": "unknown", "censored": True}
```

同一批数据中可以混用元组和字典。不同字典 schema 会按键集合缓存字段映射。

### 聚合计数

如果上游已经按单元格汇总，可以使用 `add`。

```python
acc.add(time=12, cause="cancer", count=3)
acc.add(time=12, cause=0, count=2, censored=True)
```

也可以合并另一个 `CompetingRiskAccumulator`。

## 统计口径

设某个不同时间点为 `t`。

- `Y_t` 是 `t` 之前的风险集，包含所有发生在 `t` 或更晚的记录，也包含在 `t` 同时删失的记录。
- `d_k(t)` 是原因 `k` 在 `t` 的事件数。
- `d(t) = Σ_k d_k(t)`。
- `c(t)` 是 `t` 的删失数。

采用生存分析中常见的同时点顺序，即同一时间先处理事件，再处理删失。删失记录在该时间点仍进入事件风险集，事件计算完成后才从后续风险集移除。

Aalen-Johansen 递推为

```text
CIF_k(t) = CIF_k(t-) + S(t-) * d_k(t) / Y_t
S(t)     = S(t-) * (1 - d(t) / Y_t)
F_all(t) = 1 - S(t)
```

在竞争风险模型中，不同原因互斥，因此

```text
Σ_k CIF_k(t) = F_all(t)
```

其他竞争事件不会被当成某条单原因 Kaplan-Meier 曲线中的删失。组件始终使用共享风险集和 Aalen-Johansen 增量。

浮点单独累加可能产生一个 ULP 的顺序差异。报告中的 `overall_risk` 会取标准全因递推值和逐类型普通求和值中的保守上界，使 `sum(类型曲线) <= overall_risk` 在普通浮点求和下也成立。`conservation` 同时记录精确误差。

## 输出结构

`CIFReport` 提供以下主要字段。

- `times`，所有发生过竞争事件的公共时间网格。
- `all_times`，包含仅发生删失的时间，相当于额外保留一次时点对齐。
- `event_types`，排序后的事件原因。
- `overall_risk`，与 `times` 对齐的总体风险。
- `cause_values`，每个原因在公共事件时间网格上的累计值。
- `curves`，每个原因的稀疏阶跃曲线，只保存该原因实际发生事件的时间点。
- `curve(cause)`，返回 `Curve`，支持 `curve.values`、`curve.times` 和 `curve.at(time)`。
- `tie_groups`，同刻多事件或多类型分组。
- `overlap_pairs`，不同原因共享时点、共同事件计数和同刻主体对数。
- `conservation`，类型和与总体风险的误差及守恒状态。
- `as_dict()` 和 `to_json()`，用于序列化。

`Curve.at(time)` 使用事件后阶跃语义。查询时间等于事件时间时返回该事件处理后的值。

## 零类型与空状态

默认配置下，类型 `0` 是删失代码，因此 `report.curve(0)` 返回

```text
status = "censored_type"
times = []
values = []
at(any_time) = 0.0
```

这是明确的空状态，不会执行零除。

如果业务数据把 `0` 当作合法事件原因，可显式切换策略。

```python
acc = CompetingRiskAccumulator(zero_type_policy="cause")
```

此时 `(1, 0)` 和 `(2, 0)` 会形成原因 `0` 的 CIF 曲线。

空类型策略支持 `"censor"`、`"ignore"` 和 `"error"`。

```python
CompetingRiskAccumulator(empty_type_policy="ignore")
CompetingRiskAccumulator(empty_type_policy="error")
```

没有任何记录时，`result()` 返回 `n_subjects=0`、空时间网格和空曲线状态。查询未出现的原因返回 `status="empty"`。

## 命令行

从 JSONL 文件计算报告，每行可以是数组或对象。

```bash
python3 -m competing_risks compute \
  --input examples/records.jsonl \
  --output artifacts/cif-report.json
```

也可以从标准输入读取。

```bash
cat records.jsonl | python3 -m competing_risks compute --input -
```

运行性能基准。

```bash
python3 -m competing_risks benchmark --output artifacts/benchmark-report.json
python3 benchmarks/bench_throughput.py
```

安装为可选的控制台工具。

```bash
python3 -m pip install -e .
competing-risks-cif compute --input records.jsonl --output report.json
```

## 验证

运行单元测试。

```bash
./run_tests.sh
```

运行完整验收，包括单元测试、手工分数样例、100 组随机数据与 `Fraction` 精确参考的差分、分片和乱序等价、空状态以及吞吐闸门。

```bash
./run_acceptance.sh
```

完整检查入口。

```bash
./run_checks.sh
```

本次环境最近一次 `./run_acceptance.sh` 的结果保存在 `artifacts/acceptance-report.json`。13 个 unittest 全部通过，100 组随机差分的最大绝对误差为 `6.661338145727317e-16`，守恒违例为 0。验收中的吞吐结果为混合负载中位约 `3,078,618` 条/秒，高基数负载（150 万条记录、接近 150 万个活跃时间）中位约 `2,541,312` 条/秒，均高于 `1,500,000` 条/秒门槛。性能数字会随机器负载变化，验收脚本会重新测量并写入报告。

`artifacts/unittest.log` 保存测试输出，`artifacts/acceptance-run.log` 保存验收终端输出，`artifacts/benchmark-report.json` 保存默认规模基准的逐轮耗时和状态估算。

## 复杂度与状态增长

更新热路径对每条记录做平均 O(1) 的稀疏计数。状态只保存实际出现的 `(时间, 类型)` 单元格和删失时间计数，不保存原始记录。最终排序复杂度为 O(T log T)，其中 T 是不同时间数。报告曲线构造复杂度与输出的时间和类型单元格数量同阶。

## 目录

```text
competing_risks/
  accumulator.py   流式输入、分类、稀疏状态和合并
  engine.py         Aalen-Johansen 计算与报告
  model.py          曲线和报告数据结构
  reference.py      Fraction 精确参考实现
  benchmark.py      确定性吞吐负载
  cli.py            命令行入口
  io.py             JSONL 读写
  sorting.py        时间和类型稳定排序
tests/              unittest 正确性和回归测试
acceptance.py       端到端验收与性能闸门
benchmarks/         基准脚本
examples/           快速示例
artifacts/          验收和基准证据
```
