# 版本化模型指标快照平台

本项目用 Go 标准库实现一个可嵌入的模型持续评估核心，维护只追加的版本化指标快照。它覆盖迟到标签、模型回滚、重复事件、并发指标更新、崩溃恢复和版本删除后的历史只读要求。

## 约束到实现的对应关系

| 需求 | 实现保证 | 回归测试 |
| --- | --- | --- |
| 每个快照与冻结批处理一致 | 批次创建时固定有序样本 ID、样本集 SHA-256、模型版本和标签版本。发布时按固定样本清单确定性计算指标，并为快照内容生成校验和 | `TestSnapshotMatchesFrozenBatch` |
| 迟到标签 | 发布前到达的标签进入当前批次并参与冻结计算。发布后批次立即冻结，新标签返回 `ErrBatchFrozen`。修正标签必须开新批次并生成新标签版本和新快照 | `TestLateLabelAfterFreezeCreatesNewSnapshot` |
| 旧版本不能覆盖新版本 | 快照版本由 Store 全局单调分配，没有更新或覆盖快照的 API。重复发布同一批次返回原快照。发布支持 `ExpectedLatest` 乐观并发检查 | `TestSnapshotVersionsAreAppendOnlyAndCannotBeOverwritten` |
| 模型版本回滚 | 回滚不是改写当前指针，而是用旧模型版本打开新批次并发布一个更高快照号。快照记录 `RollbackInfo`，旧快照仍保留原模型版本和指标 | `TestMixedModelVersionIsRejectedAndRollbackIsAppendOnly` |
| 不能混用模型版本 | 批次在 `OpenBatch` 时固定 `ModelVersionID`。事件携带不同模型版本时被拒绝，且不会进入聚合状态 | 同上 |
| 重复事件 | 每个事件有 `EventID`，批次维护幂等集合。并发重试只有一个事件生效，其余计入 `DuplicateCount` | `TestDuplicateEventsAndConcurrentMetricUpdates` |
| 并发指标更新 | 每个批次一把互斥锁，整批事件在锁内顺序应用。不同批次并行。Store 元数据使用读写锁。竞态测试由 `go test -race` 覆盖 | 同上 |
| 恢复后不能累积旧事件 | 持久化目录使用 JSONL WAL 重放已应用事件。恢复后相同 `EventID` 仍幂等，低序号事件被序号围栏拒绝。快照记录带校验和 | `TestRecoveryDoesNotAccumulateOldEvents`、`TestDeletedVersionsKeepSnapshotsReadOnlyAndRecoverable` |
| 版本删除后历史快照只读 | 删除模型或标签只写墓碑并阻止新批次引用，不删除快照。快照深拷贝返回，快照文件写入后权限为 `0444` | `TestDeletedVersionsKeepSnapshotsReadOnlyAndRecoverable` |
| 每秒处理 200 万事件 | 高吞吐批量 API、紧凑聚合状态、字符串映射和多生产者压测。验收脚本实测 200 万事件约 0.79 秒，吞吐约 254 万事件/秒 | `scripts/acceptance.sh`、`artifacts/benchmark-report.json` |

## 核心生命周期

1. 注册不可变模型版本和标签版本。相同 ID 与相同内容重复注册是幂等的，相同 ID 不同内容返回冲突。
2. 打开评估批次。批次固定 `BatchID`、`EvaluationID`、`ModelVersionID`、有序 `SampleIDs` 和可选 `LabelVersionID`。
3. 批量摄入 `prediction`、`label`、`observation` 或 `metric` 事件。`EventID` 负责幂等，`Seq` 负责批次内单调围栏。
4. 等待预测和标签完整后调用 `PublishBatch`。默认严格检查每个样本都有预测和有效标签。
5. Store 计算分类指标和自定义指标，分配下一个单调 `SnapshotVersion`，写入只追加快照、WAL 记录和 `snapshots/<version>.json`。
6. 发布后的批次临时样本状态、指标累加器和事件去重集合被释放。快照仍保留样本 ID、摘要、标签摘要、指标、计数和校验和。

迟到标签在冻结前可以继续到达。冻结后的标签不会修改旧快照。需要修正时创建新批次、新标签版本和新快照。模型回滚采用同样的追加语义。

## 指标口径

冻结快照内置以下确定性指标。

- `sample_count`
- `prediction_count`
- `label_count`
- `matched_count`
- `correct_count`
- `accuracy`
- `score_sum`、`score_count`、`mean_score`
- 每个类别 `class_<label>_support`、`class_<label>_predicted`、`class_<label>_tp`、`class_<label>_fp`、`class_<label>_fn`
- 可计算时分母非零的 `class_<label>_precision`、`class_<label>_recall`、`class_<label>_f1`

自定义指标事件支持 `sum`、`counter`、`min`、`max`、`gauge` 和 `last`。内置指标名是保留名。

## 快速开始

运行完整验收，包括格式化、vet、race 测试、构建、确定性演示、200 万事件基准和报告断言。

```bash
./scripts/acceptance.sh
```

也可以使用 Make。

```bash
make test
make race
make demo
make bench
make acceptance
```

只运行 Go 测试。

```bash
go test -count=1 ./...
```

运行带竞态检测的测试。

```bash
go test -race -count=1 ./...
```

运行确定性端到端演示。

```bash
go run ./cmd/evalplatform demo --output artifacts/demo-report.json
```

运行 200 万事件基准。

```bash
go run ./cmd/evalplatform benchmark \
  --events 2000000 \
  --workers 16 \
  --chunk-size 10000 \
  --samples 10000 \
  --output artifacts/benchmark-report.json
```

## 库调用示例

```go
package main

import (
	"fmt"

	"github.com/Christopher44007568/20261211/uid5-0072/snapshot"
)

func main() {
	store, err := snapshot.NewStore(snapshot.Options{DataDir: "./data"})
	if err != nil {
		panic(err)
	}
	defer store.Close()

	if _, err := store.RegisterModel("model-a@v2", "model-digest"); err != nil {
		panic(err)
	}
	if _, err := store.RegisterLabel("labels-2026-12-11", map[string]string{
		"s1": "cat",
		"s2": "dog",
	}); err != nil {
		panic(err)
	}

	if _, err := store.OpenBatch(snapshot.OpenBatchOptions{
		BatchID:        "batch-2026-12-11",
		EvaluationID:   "continuous-eval",
		ModelVersionID: "model-a@v2",
		LabelVersionID: "labels-2026-12-11",
		SampleIDs:      []string{"s1", "s2"},
	}); err != nil {
		panic(err)
	}

	report, err := store.IngestBatch("batch-2026-12-11", []snapshot.Event{
		{
			EventID:    "pred-s1-001",
			Seq:        1,
			Kind:       snapshot.EventPrediction,
			SampleID:   "s1",
			Prediction: "cat",
			Score:      0.91,
		},
		{
			EventID:    "pred-s2-001",
			Seq:        2,
			Kind:       snapshot.EventPrediction,
			SampleID:   "s2",
			Prediction: "dog",
			Score:      0.88,
		},
	})
	if err != nil || len(report.Errors) != 0 {
		panic(fmt.Sprintf("ingest failed: %v %+v", err, report.Errors))
	}

	snap, err := store.PublishBatch("batch-2026-12-11", snapshot.PublishOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("snapshot=%d accuracy=%.2f\n", snap.Version, snap.Metrics["accuracy"].Value)
}
```

不指定 `DataDir` 时使用纯内存 Store，适合单元测试和压测。指定目录后会启用 WAL 和只读快照文件。

## 验证结果

在当前 Ubuntu 24.04、16 个 CPU 可用的容器中，`scripts/acceptance.sh` 的最新结果为。

```text
go test -race -count=1 ./...    ok
2,000,000 events                applied=2,000,000
throughput                      2,535,763 events/s
ingest elapsed                  0.7887 s
heap alloc                      165 MB
demo first accuracy             0.75
rollback snapshot accuracy      1.0
recovery versions               [1 2]
report assertions               10/10 PASS
```

基准口径是公共 `IngestBatch` 批量 API 的进程内引擎负载，计时包含事件对象和 ID 构造。它不包含 JSON 解码、网络传输和每条事件的磁盘 `fsync`。编译后的二进制多次运行约为 290 万事件/秒。

## 代码结构

```text
cmd/evalplatform/main.go       CLI 入口，提供 demo 和 benchmark
snapshot/model.go              领域类型、错误、校验和
snapshot/batch.go              批次状态、幂等、序号围栏、指标计算
snapshot/store.go              版本注册、批次、发布、快照、WAL 重放
snapshot/wal.go                JSONL WAL 和快照文件路径
snapshot/benchmark.go          200 万事件并发基准
snapshot/demo.go               覆盖全部关键约束的确定性演示
snapshot/snapshot_test.go      一致性、并发、恢复和删除测试
snapshot/benchmark_test.go     基准测试和环境变量门控的 200 万阈值测试
scripts/acceptance.sh          一键验收
scripts/check_reports.sh       验收报告断言
```

## 边界与部署说明

当前交付是单进程可嵌入核心和本地 WAL，适合作为评估平台的版本化状态机和验收基准。多实例或分布式部署时，应把 WAL 替换为共享追加日志或消息队列，并由一个批次所有者执行发布。批次身份、模型/标签固定、单调快照号、幂等键和序号围栏可以直接沿用。

WAL 用于崩溃恢复和审计。当前实现保留已应用事件日志，生产长时间运行时可在快照检查点完成后轮转或归档 WAL。内存中的高频样本和去重状态在批次发布后释放，快照和版本元数据只随活跃批次、模型/标签版本和快照版本增长。
