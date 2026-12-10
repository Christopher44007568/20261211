# 测量方法一致性评估

本项目为 UID 5-0033 交付一个从零实现的测量方法一致性评估内核。它支持成对观测、单边缺失、重复投递、单位差异、极端离群点和乱序数据片，并保证流式分片结果与一次性规范化计算的统计值和超界样本集合一致。

实现语言为 Go，仅使用标准库，模块名为 `measurementagreement`。要求 Go 1.22 或更高版本。

## 一键验证

```bash
./run_tests.sh
```

该脚本依次执行 `gofmt` 检查、`go vet`、Go 单元与分片等价测试、CLI 构建，以及 `tests/acceptance.py` 的独立 Python 差分验收和百万对吞吐门禁。最近一次完整运行结果为 `ALL CHECKS PASSED`，验收报告写入 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)。

单独运行 Go 测试：

```bash
go test ./... -count=1
```

构建 CLI：

```bash
go build -o build/agreement ./cmd/agreement
```

分析示例数据：

```bash
./build/agreement analyze examples/sample.jsonl \
  --output artifacts/example-report.json
```

Flag 可以放在输入文件之后。多个 JSONL、NDJSON、JSON 数组、CSV 或 TSV 文件可以作为多个数据片同时传入。

## 统计口径

默认采用 Bland-Altman 一致性评估的标准约定：

1. 先把 A、B 两个方法的测量值转换到同一规范单位。
2. 每对的差值定义为 `d = B_canonical - A_canonical`。
3. 平均偏差为 `mean(d)`。
4. 差值散布默认使用样本标准差 `ddof=1`。
5. 95% 一致性界限为 `mean(d) ± 1.96 * sd(d)`。
6. 当 `d < lower` 或 `d > upper` 时，该配对进入超界集合。恰好等于界限的值按界内处理。
7. 超界结果按差值和稳定 ID 排序，输出顺序不依赖输入顺序。

统计汇总把每个 `float64` 差值视为精确二进制值，使用 `math/big.Rat` 计算和、平方和与离差平方和，再以 128 位中间精度计算平方根。这样不同分片到达顺序或 map 遍历顺序不会改变最终报告。需要使用总体标准差时可设置 `--ddof=0`，需要标准正态 95% 分位时可使用 `--confidence=0.95`。

## 输入契约

### JSONL/NDJSON

每行一个 JSON 对象。常用字段别名包括：

| 语义 | 支持字段 |
| --- | --- |
| 稳定样本标识 | `id`, `sample_id`, `pair_id`, `sample`, `key`, `uid`, `observation_id` |
| 方法 A | `a`, `x`, `method_a`, `methodA`, `first`, `left`, `reference`, `ref`, `method1`, `measurement_a` |
| 方法 B | `b`, `y`, `method_b`, `methodB`, `second`, `right`, `test`, `method2`, `measurement_b` |
| A 单位 | `a_unit`, `unit_a`, `units_a`, `unitA`, `unit1`, `left_unit`, `reference_unit` |
| B 单位 | `b_unit`, `unit_b`, `units_b`, `unitB`, `unit2`, `right_unit`, `test_unit` |

坐标可以是 JSON 数字或数字字符串。`null`、空 CSV 单元格或缺失坐标表示单边缺失，会被计数并排除在配对之外，不会补零。

解析器还接受顶层 JSON 数组，以及 `{"records": [...]}`、`data`、`rows`、`items`、`observations`、`samples` 等分片信封。

### CSV/TSV

CSV 必须包含方法 A 和方法 B 列，表头可使用上述别名。带 BOM 的表头会自动处理。`.tsv` 默认使用制表符分隔，也可以通过 `--delimiter` 指定分隔符。

## 去重、重复测量与分片合并

有稳定 ID 时，配对身份是该 ID。同一 ID 的完全相同规范记录只计算一次，重复投递计入 `duplicate_observations`，不会增加 `valid_pairs`。

没有 ID 时，使用规范后的 `(A, B)` 两个 `float64` 位模式作为内容键，完全相同的配对只保留一次。

同一 ID 若出现数值冲突，程序返回明确的 `conflicting repeated observation` 错误。它不会按到达顺序选择某一条，因为那样会使结果依赖乱序。完全相同的重复测量和跨数据片重复投递由幂等索引处理。

每个数据片可以创建独立的 `Evaluator`，最后通过 `Merge` 合并。合并使用相同的稳定 ID 和内容键，因此同一配对位于不同分片、分片边界变化或参数顺序反转时，统计值和超界集合保持一致。

## 单位差异

内置常见长度、质量、体积、时间、压力和百分比换算，也支持摄氏度、华氏度和开尔文的仿射温度转换。规范单位分别为米、克、升、秒、千帕和摄氏度。

未知单位默认报错，避免静默使用错误比例。可以通过命令行添加换算因子：

```bash
./build/agreement analyze measurements.jsonl \
  --unit-factor=mm=0.001 \
  --unit-factor=cm=0.01 \
  --output report.json
```

也可以设置 `--allow-unknown-units`，把未知单位视为比例 1。所有换算在差值和统计之前完成。正尺度变换只会按同一比例缩放均值、标准差和界限，超界样本 ID 集合不变。

## Go API

```go
cfg := agreement.DefaultConfig()
evaluator := agreement.NewEvaluator(cfg)

for _, pair := range pairs {
    if err := evaluator.AddPair(pair); err != nil {
        return err
    }
}

report := evaluator.Result()
fmt.Printf("n=%d mean=%v sd=%v outliers=%v\n",
    report.Counts.ValidPairs,
    *report.MeanBias,
    *report.DifferenceSpread,
    report.OutlierIDs,
)
```

流式记录可使用 `AddRecord(agreement.Record{ID: "s1", A: &a, B: &b})`。一次性批处理可直接调用 `agreement.Analyze(pairs, cfg)` 或 `agreement.AnalyzeRecords(records, cfg)`。

## 性能与内存

百万对核心接收入口可运行：

```bash
./build/agreement bench \
  --pairs=1000000 \
  --runs=3 \
  --warmup=1 \
  --report artifacts/benchmark.json \
  --gate-min-rate=1000000
```

在当前共享 Ubuntu 24.04、16 逻辑 CPU 主机上，最后一次完整 `./run_tests.sh` 中，内核微基准 `BenchmarkEvaluatorAddPair` 为 `417.5 ns/pair`，等价约 `2,395,210` 对/秒；Python 验收的三轮百万对 CLI 接收入口速率为 `2,424,780`、`2,640,094` 和 `2,676,661` 对/秒，中位数为 `2,640,094` 对/秒。该计时范围是公开的 `AddPair` 流式接收入口，包含单位转换、有限值检查、稳定去重和差值索引更新，不包含最终报告统计。共享主机上的并行任务会造成采样波动，原始速率保存在验收报告中。

程序不保存原始数据片或到达顺序。活跃状态包含按稳定身份保存的唯一配对索引和按差值建立的集合，复杂度随有效配对数和不同差值数量增长。报告中的 `state.unique_pairs`、`state.distinct_differences` 和 `state.difference_buckets` 可直接观察该规模。

## 验证覆盖

- 手工计算的均值、样本 SD、界限和唯一超界样本。
- 单边缺失不补零，缺失行中的极端值不会进入配对。
- 同一 ID 重复投递不增加有效配对数。
- 260 个随机配对加 3 个明确极端值，与 Python `statistics.mean` 和 `statistics.stdev` 的一次性参考结果对拍。
- 1、3、7 个分片、随机重排和反向文件参数顺序产生完全相同的报告。
- 毫米/厘米/米混合单位转换和整体放大 100 倍后的成员关系不变。
- JSONL、JSON 信封、CSV、TSV 和标准输入路径。
- `go test -race ./...` 通过。
- 一键脚本保存 [artifacts/add-pair-bench.log](artifacts/add-pair-bench.log)、[artifacts/acceptance-report.json](artifacts/acceptance-report.json) 和 [artifacts/benchmark-1m-acceptance.json](artifacts/benchmark-1m-acceptance.json)。

本实现不删除任何极端离群点，不进行补零，也不根据数据片顺序改变统计成员。
