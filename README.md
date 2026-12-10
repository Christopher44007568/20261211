# chunk-f1-aggregator

一个零第三方运行时依赖的 Python 序列标注 chunk F1 聚合器。它把任意有序分块中的 BIO/BIOES 标签还原为原序列上的半开实体 `[start, end)`，按 `(sequence_id, start, end, label)` 做实体级精确匹配，并输出微平均 precision、recall、F1 以及逐类型指标。

核心保证是流式分块结果与完整序列参考一致。跨块实体只保留解析前沿，在实体闭合的块中恰好产出一次；同跨度不同类型计为 gold FN 和 predicted FP，不会计为命中；重复规范实体只计一次。

## 快速运行

环境要求 Python 3.10 或更高，不需要安装第三方包。

```bash
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 -m chunk_f1.cli eval examples/sample_chunks.jsonl --check-parity --audit
python3 -m chunk_f1.cli bench --tokens 1000000 --chunk-size 1024 --repeats 5 --strict
```

一键脚本会依次运行单元测试、500 组随机对拍与硬场景验收、百万 token 基准和示例。

```bash
bash run_all_tests.sh
```

也可以从源码目录直接使用，或执行 `python3 -m pip install -e .` 后使用 `chunk-f1` 命令。

## 流式 API

```python
from chunk_f1 import ChunkF1Aggregator

aggregator = ChunkF1Aggregator()

aggregator.add_chunk({
    "sequence_id": "news-001",
    "chunk_id": "c0",
    "start": 0,
    "gold_labels": ["B-PER", "I-PER"],
    "pred_labels": ["B-PER", "I-PER"],
})

aggregator.add_chunk({
    "sequence_id": "news-001",
    "chunk_id": "c1",
    "start": 2,
    "gold_labels": ["I-PER", "O", "B-ORG", "I-ORG"],
    "pred_labels": ["I-PER", "O", "B-ORG", "I-ORG"],
})

report = aggregator.finish()
print(report.precision, report.recall, report.f1)
print(report.by_label["PER"].f1)
```

`start` 是该块第一个 token 在原序列中的全局下标。未提供 `start` 时，聚合器按同一 `sequence_id` 已消费的标签长度推进偏移。不同 `sequence_id` 的块可以交错到达，状态按序列隔离，因此跨边界实体不会失去原序列身份。

也可以使用更直接的方法。

```python
aggregator.add(
    gold_labels,
    pred_labels,
    sequence_id="news-001",
    start=0,
    chunk_id="c0",
)
report = aggregator.compute()
```

`add_chunk` 接受常见字典别名，包括 `seq_id/doc_id/document_id`、`offset/start_token/begin`、`gold_labels/gold_tags/true_labels/y_true/reference`、`pred_labels/pred_tags/predicted_labels/y_pred/predictions`。它也接受 `(gold, pred)`、`(sequence_id, gold, pred)`、`(start, gold, pred)` 和 `(sequence_id, start, gold, pred)` 等位置形式。

## 完整序列参考与逐项审计

需要以完整序列为基准或输出错误明细时，使用独立参考实现。

```python
from chunk_f1 import evaluate_sequence, evaluate_chunks

report, audit = evaluate_sequence(
    gold_labels,
    pred_labels,
    sequence_id="news-001",
    scheme="auto",
    audit=True,
)

print(report.to_dict())
print(audit.matched)
print(audit.missing)
print(audit.spurious)
print(audit.type_mismatches)

chunk_report = evaluate_chunks(chunk_records, audit=True)
```

`EntityAudit` 逐项给出命中实体、gold 漏识别实体、pred 多识别实体、同跨度类型错误和重复键数量。`acceptance.py` 中的随机对拍会比较流式聚合器、`evaluate_chunks` 重组结果和 `evaluate_sequence` 整序列结果。

## 指标口径

- 实体区间为半开区间 `[start, end)`，坐标始终相对于未分块的原序列。
- 实体身份包含 `sequence_id`、`start`、`end` 和 `label`。
- 只有区间和类型完全相同才计为 true positive。
- 同区间但类型不同的实体对不计命中，分别进入 FN 和 FP，并记录为 `type_mismatch`。
- 微平均计数为 `TP`、`gold_entities`、`predicted_entities`，然后计算 `P=TP/predicted`、`R=TP/gold`、`F1=2PR/(P+R)`。
- `by_label` 按标签分别统计 gold、predicted、TP 和指标。
- 分母为零时默认返回 `0.0`，可通过 `zero_division` 调整。

标签解析支持 `B-TYPE/I-TYPE`、`B-TYPE/I-TYPE/E-TYPE/S-TYPE` 和裸实体类型连续段。`None`、空字符串、`O`、`NA` 等缺失或外部标签按非实体处理。`scheme="auto"` 会按标签形态选择 BIO/BIOES 或 RAW；显式传入 `bio`、`bioes` 或 `raw` 可固定口径。

## 分块边界与重复处理

流式内核为每个未完成序列维护两个 `TagStreamParser`，分别处理 gold 和 pred。块尾仍为 `B` 或 `I` 的实体保存在解析前沿中，下一块从全局偏移继续拼接。实体在后续块中遇到 `O`、`E`、`S` 或序列结束时才闭合，因此一个跨块实体只会生成一个规范 `Entity`。

每个块中已经闭合的 gold/pred 实体会立即按规范键求交集并更新全局计数，随后释放当前块实体列表。聚合器不保存全部历史实体。`state_snapshot()` 返回未完成序列数、两侧开放实体数和前沿槽位。

重复规范实体通过 `(sequence_id, start, end, label)` 去重。直接实体输入和整序列参考使用规范集合。带 `chunk_id` 的重复投递可在构造时启用 `deduplicate_chunk_ids=True`，相同 `(sequence_id, chunk_id)` 的块只处理一次。

## CLI 输入

`eval` 支持 JSON、JSONL/NDJSON 和简单 CoNLL 风格文件。JSON 可以是块列表，也可以是包含 `chunks`、`records`、`sequences` 或 `samples` 的对象。

```bash
python3 -m chunk_f1.cli eval examples/sample_chunks.jsonl \
  --output artifacts/sample-report.json \
  --check-parity --audit
```

CoNLL/TSV 每行使用 `token gold pred` 三列，空行或 `-DOCSTART-` 分隔序列。

```bash
python3 -m chunk_f1.cli eval corpus.conll --scheme bio --audit
```

基准命令只计时聚合过程，不包含测试数据生成。

```bash
python3 -m chunk_f1.cli bench \
  --tokens 1000000 \
  --chunk-size 1024 \
  --repeats 5 \
  --gate 1000000 \
  --strict \
  --output artifacts/benchmark-report.json
```

## 验证结果

最近一次在本机 Python 3.12.3、Ubuntu 24.04 WSL2、16 逻辑核环境运行。共享机器负载会带来波动，因此验收使用多轮中位速率。

- 单元测试：`14/14` 通过，日志在 `artifacts/unit-tests.log`。
- 独立验收：`10/10` 通过，报告在 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)。
- 随机差分：500 组随机长度、随机切点、BIO/BIOES、类型错误、边界错误和缺失标签，流式结果与整序列参考计数及 F1 完全一致。
- 百万 token 基准，每轮包含 gold/pred 两套标签解析和完整计数：
  - chunk size 4096，三轮中位约 `1,271,238 tokens/s`。
  - chunk size 1024，三轮中位约 `1,566,292 tokens/s`。
  - chunk size 256，三轮中位约 `1,647,963 tokens/s`。
- 五次专用 chunk size 1024 基准的中位约 `1,737,695 tokens/s`，各轮约 `1,709,837` 至 `1,782,565 tokens/s`，报告在 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)。
- 状态探针输入 5000 个交错序列，每个序列在块尾保留一个 gold 和一个 pred 跨块实体。快照为 `unfinished_sequences=5000`、`open_gold_entities=5000`、`open_predicted_entities=5000`，只保存 O(活跃跨块前沿) 状态，不保存全部已完成实体。

## 目录结构

```text
chunk_f1/model.py       Entity、指标计数和 F1 数据结构
chunk_f1/tags.py        BIO/BIOES/RAW 增量解析与跨块状态
chunk_f1/inputs.py      多种 chunk/entity 输入形状归一化
chunk_f1/reference.py  完整序列参考、重组和逐项审计
chunk_f1/aggregator.py 流式 ChunkF1Aggregator
chunk_f1/benchmark.py   确定性百万 token 与状态探针
chunk_f1/cli.py         eval/bench 命令行
tests/test_chunk_f1.py 13 个 unittest
acceptance.py           10 项独立验收和性能闸门
examples/               JSONL 样例与 quickstart
run_all_tests.sh        一键测试、验收、基准和示例
```
