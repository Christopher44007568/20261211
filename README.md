# 分布式排序质量聚合器

这个工程实现多 shard 排名结果的确定性聚合，覆盖重复文档、同分排序、缺失 shard、版本错位和分布式扇出延迟控制。

## 交付内容

- `protocol.go` 定义候选、分片响应、聚合请求、聚合结果和流量统计结构。
- `aggregator.go` 实现无状态、确定性的协调端聚合。
- `shard.go` 实现分片本地去重、本地排序和前 K 同分边界扩展。
- `http.go` 提供标准库 HTTP shard handler 和并发扇出客户端。
- `cmd/aggregator-demo` 提供可直接运行的三 shard 演示。
- `*_test.go` 覆盖正确性、乱序输入、版本错位、缺失 shard、HTTP 慢响应和性能基准。

## 排序与去重规则

全局排序使用以下全序，结果不会随 shard 响应顺序改变。

1. 分数按降序排列。
2. 分数相同时，文档 ID 按字典序升序排列。
3. 重复文档只输出一次，全局分数取所有来源中的最高分。
4. `primary_source` 选择达到该全局最高分的最小 shard ID。
5. `sources` 按 shard ID 升序列出所有包含该文档的来源。
6. 分片内部的重复文档先在本地去重，同一文档保留最高分。

分片返回本地前 K，并额外返回所有与本地第 K 名同分的文档。这样即使同文档在不同 shard 的分数不同，或全局同分文档需要按文档 ID 打破平局，也不会漏掉有资格进入全局前 K 的候选。

## 缺失与版本语义

每个请求都携带目标 `generation`。

- 匹配 generation 的响应参与当前榜单。
- 更旧 generation 的响应进入 `stale_shards`，不参与当前榜单。
- 更新 generation 的响应进入 `future_shards`，不参与当前榜单。
- 超时、连接失败或未响应的 shard 进入 `missing_shards`。
- `partial=true` 表示至少一个预期 shard 未提供当前 generation 的可用响应。
- 部分结果是“已到达 shard 范围内”的精确排序，不会使用旧榜单补位；调用方必须检查 `partial`，不能把它解释成包含所有预期 shard 的全局精确结果。
- `LocalShard.Replace` 拒绝更旧 generation，防止本地状态被旧榜单覆盖。

如果同一个 shard 的旧响应和新响应都到达，协调端使用当前 generation 的响应，并从 stale 诊断列表中移除该 shard。同一 shard 的不同响应若上报不同原始候选总数，会返回错误，避免流量分母不一致。

## 流量约束

流量按候选记录统计，不把固定 HTTP 头、JSON 信封和请求元数据计入候选流量。

```text
factor = sent_candidate_records / raw_candidate_total
```

工程使用整数比较执行约束，避免浮点边界误差。

```text
sent_candidate_records * 10 <= raw_candidate_total * 13
```

分片裁剪后发送的候选记录数不会超过该 shard 的原始候选数，因此全量候选记录的流量系数不超过 1.0，满足 1.3 倍上限。重复候选仍会作为传输记录计数，`duplicate_candidates` 只用于统计去重发生次数，不会重复计分或重复输出。

## 延迟预算

HTTP 扇出默认使用 50 ms 超时，慢 shard 会被记录为缺失，不会拖垮整个请求。协调端合并是无状态纯计算，在基准环境中 16 shard、10,000 个原始候选、K=100 的聚合耗时约 0.67 ms，为网络和 HTTP 处理保留预算。

```text
BenchmarkAggregate16Shards10000RawCandidates-16   674102 ns/op   786009 B/op   6055 allocs/op
BenchmarkLocalShardTopCandidates-16                  1784 ns/op     2688 B/op      1 allocs/op
```

这些数字测量本地 Go 计算，不把真实网络往返计入约 0.67 ms。HTTP 路径由 50 ms 扇出超时和少量合并时间组成，默认配置面向 80 ms 端到端预算。

## 运行方式

```bash
go test ./...
go test -race ./...
go test -bench=. -benchmem -run='^$' ./...
go run ./cmd/aggregator-demo
```

## Go API 示例

```go
result, err := rankingaggregator.Aggregate(rankingaggregator.AggregateRequest{
    Generation:     9,
    K:              100,
    ExpectedShards: []string{"shard-a", "shard-b"},
    Responses: []rankingaggregator.ShardResult{
        {
            ShardID:         "shard-a",
            Generation:      9,
            TotalCandidates: 1000,
            Candidates: []rankingaggregator.Candidate{
                {DocID: "doc-1", Score: 100},
            },
        },
    },
})
```

HTTP 扇出示例。

```go
result, err := rankingaggregator.FanOut(ctx, rankingaggregator.FanOutConfig{
    Generation: 9,
    K:          100,
    Timeout:    50 * time.Millisecond,
    Endpoints: []rankingaggregator.ShardEndpoint{
        {ShardID: "shard-a", Endpoint: "http://127.0.0.1:18081/candidates"},
    },
})
```

Shard handler 使用 `GET /candidates?k=100&generation=9`，返回 `ShardResult` JSON。返回内容携带 shard 当前 generation，协调端据此把版本不符的响应归类为 stale 或 future。

## 正确性验证

`TestRandomizedAggregateMatchesBruteForceOracle` 随机生成最多 8 个 shard、重复文档、同 shard 重复 ID 和大量同分候选，然后将聚合结果与不做裁剪的暴力全量排序逐字段比较。测试同时打乱 shard 响应顺序，验证输出和来源归因完全一致。

HTTP 测试覆盖正常扇出、慢 shard 超时和重复端点。版本测试覆盖旧响应、新响应、旧后到新、缺失 shard 和本地拒绝旧 generation。
