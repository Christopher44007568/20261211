# PromQL Parser

一个零第三方依赖的 PromQL 词法与结构解析器，使用 Go 标准库实现。它把完整查询解析为带精确源范围的 token 流和表达式树，并在第一个词法或结构错误处返回稳定错误。

## 交付内容

- `promql/lexer.go`：手工词法扫描，覆盖标识符、标签名、函数名、数字、时长、字符串、注释、运算符和分隔符。
- `promql/parser.go`：递归下降解析与 Pratt 优先级，保留括号、聚合位置、二元修饰符、区间向量和子查询结构。
- `promql/ast.go`：JSON 友好的表达式树节点和源范围模型。
- `promql/semantics.go`：PromQL 函数表、聚合表、时长解析、字符串转义和解码。
- `promql/validate.go`：选择器、区间目标、`bool` 修饰符等结构语义检查。
- `promql/position.go`：token、范围和 `ParseError` 契约。
- `promql/parser_test.go`：语料、树结构、大小写、错误位置、Unicode 和任意切块等价测试。
- `promql/bench_test.go`：简单查询、复杂查询和混合语料基准。
- `cmd/promqlparse`：JSON CLI。
- `cmd/promqlbench`：吞吐和每次解析分配门禁。
- `run_tests.sh`、`scripts/acceptance.sh`：一键测试与端到端验收。

## 快速验证

```bash
./run_tests.sh
./scripts/acceptance.sh
```

`scripts/acceptance.sh` 会执行格式化检查、`go vet`、全部测试、CLI 成功/失败契约，并运行 100,000 条混合查询性能门禁，报告写入 `artifacts/benchmark-report.json`。

单独运行测试和基准：

```bash
go test ./... -count=1
go test ./promql -run '^$' -bench=. -benchtime=1s

go run ./cmd/promqlparse --query 'sum by (job) (rate(http_requests_total[5m]))'
echo 'up{job="api"}' | go run ./cmd/promqlparse --stdin

go run ./cmd/promqlbench --queries 100000 --gate-qps 100000 --max-alloc-bytes 65536
```

## Go API

```go
import (
    "encoding/json"
    "errors"
    "fmt"

    "github.com/feedback/promqlparse/promql"
)

func main() {
    result, err := promql.Parse(`sum by (job) (rate(http_requests_total{code=~"2.."}[5m]))`)
    if err != nil {
        var parseErr *promql.ParseError
        if errors.As(err, &parseErr) {
            fmt.Printf("%s at %d:%d: %s\n", parseErr.Code, parseErr.Position.Line, parseErr.Position.Column, parseErr.Message)
        }
        return
    }

    payload, _ := json.MarshalIndent(result, "", "  ")
    fmt.Println(string(payload))

    // 网络分片或任意字符边界切块后，拼接解析的结果与整串解析完全一致。
    chunked, _ := promql.ParseChunks("rate(", "up", "[5m])")
    _ = chunked

    byteChunked, _ := promql.ParseByteChunks([]byte("up[5"), []byte("m]"))
    _ = byteChunked
}
```

`Parse` 允许调用方等待整条表达式到达，这是题目明确允许的模式。`ParseChunks` 和 `ParseByteChunks` 只负责按原样拼接后调用同一个完整解析路径，因此不会因为切块位置产生不同的 token 范围、树或首个错误。

## JSON 契约

成功时 CLI 输出：

```json
{
  "ok": true,
  "result": {
    "query": "rate(up[5m])",
    "tokens": [
      {
        "kind": "identifier",
        "value": "rate",
        "range": {"start": 0, "end": 4, "byte_start": 0, "byte_end": 4, "line": 1, "column": 1}
      }
    ],
    "ast": {
      "type": "call",
      "name": "rate",
      "args": [
        {
          "type": "range_selector",
          "duration": {"raw": "5m", "milliseconds": 300000},
          "range": {"start": 4, "end": 10}
        }
      ],
      "range": {"start": 0, "end": 11}
    }
  }
}
```

失败时 CLI 输出到 stdout，并以退出码 `2` 结束：

```json
{
  "ok": false,
  "error": {
    "code": "UNKNOWN_FUNCTION",
    "message": "unknown function with name \"Rate\"",
    "position": {"start": 0, "end": 4, "byte_start": 0, "byte_end": 4, "line": 1, "column": 1}
  }
}
```

范围均为零基半开区间。`start`/`end` 按 Unicode 码点计数，`byte_start`/`byte_end` 按 UTF-8 字节计数，同时提供从 1 开始的 `line`/`column`。

主要 AST 节点类型包括：

- `vector_selector`、`label_matcher`
- `call`、`aggregate`
- `binary`、`unary`、`paren`
- `number`、`string`
- `range_selector`、`subquery`

树保留源码结构。例如 `(up)` 是 `paren`，`sum(x) by (job)` 与 `sum by (job) (x)` 的分组修饰符位置不同，`up[5m]` 与 `up[5m:1m]` 分别生成 `range_selector` 和 `subquery`。解析器不做求值或等价归一化，因此数值结果相同但语法树不同的查询不会被合并成同一棵树。

## 题目约束覆盖

| 要求 | 实现与验证 |
| --- | --- |
| 聚合 | 支持 `sum`、`avg`、`count`、`min`、`max`、`group`、`stddev`、`stdvar`、`topk`、`bottomk`、`count_values`、`quantile`、`limitk`、`limit_ratio`，以及 `by`/`without` 前后置形式和参数聚合。 |
| 区间向量 | 支持 `[5m]`、`[1h30m]`、毫秒/秒/分/时/日/周/年单位、`[range:step]` 子查询、`offset` 和 `@` 修饰符。 |
| 标签匹配 | 支持指标名、`{...}`、`=`、`!=`、`=~`、`!~`、引号标签名、转义字符串、正则编译检查和尾逗号。 |
| 字符串 | 支持双引号、单引号、反引号原始字符串、常见转义、`\x`、`\u`、`\U` 和八进制转义；未闭合字符串在起始引号位置报错。 |
| 未闭合括号 | 分别返回 `UNCLOSED_PARENTHESIS`、`UNCLOSED_BRACKET`、`UNCLOSED_BRACE` 或 `UNCLOSED_STRING`，位置与完整输入扫描结果一致。 |
| 任意字符切块 | 测试对每个语料逐 Unicode 码点切块、逐 UTF-8 字节切块和固定大小切块，比较完整 JSON 快照。 |
| 范围、树、首错等价 | token 范围可通过源字节切片回读；节点保存自身跨度；解析器遇首个错误立即返回。 |
| 大小写区分 | 函数表使用精确名称查找，`Rate(` 和 `RATE(` 都是未知函数；`Rate{Rate="x"}` 保留指标名和标签名大小写。指标名 `rate` 后不带 `(` 时仍是向量选择器。 |
| 未知函数、空查询、隐性修复 | 未知函数返回 `UNKNOWN_FUNCTION`；空或仅注释查询返回 `EMPTY_QUERY`；解析器不插入缺失括号、不忽略非法 token、不做错误恢复式修复。 |
| 吞吐与内存 | 本机 100,000 条混合查询门禁实测约 406,000 queries/s，平均分配约 6,336 B/query；复杂查询基准约 3.95 µs/op、11,672 B/op。门禁阈值为 100,000 queries/s 和 64 KiB/query。 |

性能数字来自当前环境的 `artifacts/benchmark-report.json` 和 `go test -bench`。不同 CPU 与并发负载会改变绝对值，但实现没有第三方依赖，热路径避免正则和反射。

## 范围说明

该项目实现 PromQL 的词法和结构解析，不连接 TSDB，不计算指标值，也不实现完整类型检查和运行时求值。函数表包含当前 PromQL 解析器中的常用函数及较新函数名，并校验参数数量；非法正则、错误时长、重复指标名和区间目标类型等结构语义会在解析阶段报错。PromQL 单元测试框架使用的 histogram 序列描述、`fill` 实验修饰符和 duration 算术表达式不属于本次查询解析核心范围。
