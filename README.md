# toml-stream

`toml-stream` 是一个从零实现的严格、分片增量 TOML 配置流解析组件。它不使用任何 TOML
解析库，只依赖 `smallvec` 保存短路径段。调用方可以把任意字节边界到达的 chunk 连续
喂给同一个 `StreamParser`；同一个完整输入无论整块读取、逐字节读取、固定小块读取还是
随机切点读取，产生的事件路径、值类型、值范围和错误偏移都一致。

## 一键验证

```bash
./run_tests.sh
```

脚本依次执行：

1. `cargo fmt --all -- --check`
2. `cargo clippy --all-targets --release -- -D warnings`
3. `cargo test --release --all-targets`（21 个集成测试）
4. `python3 acceptance.py`（构建 CLI，并用 Python 标准库 `tomllib` 做语义差分）
5. `python3 scripts/differential_fuzz.py --docs 128`（确定性合法语料和分片差分）
6. Release 100 MB 记录型负载的 120 MB/s 门禁，报告写入
   `artifacts/benchmark-report.json`

当前环境最近一次完整运行的日志在 `artifacts/run-tests-final.log`，验收报告在
`artifacts/acceptance-report.json`，差分报告在
`artifacts/differential-fuzz-report.json`。

## 需求对照

| 要求 | 实现与验证 |
| --- | --- |
| 数组表 | `[[products]]`、重复数组表、`[[routes.hops]]` 嵌套数组表和跨 chunk 表头由 `src/schema.rs` 的唯一命名空间解析；`tests/streaming.rs` 校验 `products[0]`、`routes[1].hops[1]` 等路径。 |
| 内联对象 | 支持 `{ x = 1, nested = { ... } }` 和 `{ a.b = 1, a.c = 2 }`，保留源顺序；重复内联键和“先值后扩展”均失败。 |
| 多行字符串 | 支持基本/字面量三引号字符串、转义、`#` 数据、引号连续 run 和行尾续行；闭合前保留未完成语句，闭合后再解析。 |
| 日期与时区 | 支持日期、时间、本地日期时间、`Z`、`+08:00`/`-08:00` 偏移、小数秒和日历/时间范围检查；事件保留原始拼写和明确类型。 |
| 重复键 | 根键、点号键、内联表键、重复表头、值与表冲突、数组表与普通表冲突都会返回 `DuplicateKey` 或 `TableConflict`。 |
| 任意分片一致 | 集成测试对综合夹具和 `tests/fixtures/contract.toml` 的每个单字节切点比较完整事件；Python 验收比较 15 种固定块大小和紧凑文档的全部 78 个单切点。 |
| 绝对结束位置 | `Event.start` 指向值 token 首字节，`Event.end` 指向值 token 后一个字节；Python 验收逐事件检查起始字节和结束边界。 |
| 冲突偏移一致 | `ParseError.offset` 是相对完整输入首字节的绝对偏移；错误用例和全部分片结果逐项比较。 |
| 注释不进入语法 | 词法层区分字符串、三引号和注释状态；`#` 只在字符串外开始注释，数组内注释和换行由边界扫描器正确跨越。 |
| 跨片段数组表共享命名空间 | 表头可能被拆成 `[[route` + `]]` 等 chunk；framer 先组合完整语句，schema 再按绝对键路径解析数组计数和当前元素。 |
| 文档间隔离 | `StreamParser::finish` 和 `reset` 重建 schema 与帧状态，数组索引从 0 开始；CLI 每次进程只处理一个文档。 |
| 吞吐 ≥ 120 MB/s | 最终 `./run_tests.sh` 生成的 `artifacts/benchmark-report.json` 在 100 MB 记录型负载上中位数 156.1 MB/s、最佳 156.8 MB/s，`parser_state_bytes` 为 58,309；`artifacts/benchmark-rich-report.json` 的 50 MB 富配置负载（内联表和多行字符串）中位数 134.4 MB/s、最佳 135.9 MB/s，状态约 58,389 字节。两次门禁均通过。 |
| 单流状态 < 64 KB | 未完成语句上限 48 KiB，每次 feed 最多追加 8 KiB，framer 容量为 57,344 B；`StreamParser::state_bytes()` 还计入紧凑 Schema 记账，2 万条重复数组记录测试断言总量低于 64 KiB。数组表只保留计数和当前最新元素，不随重复记录数累积历史元素。 |
| 重复键或无限展开直接失败 | 重复/冲突返回错误；值嵌套深度上限 128，超过返回 `LimitExceeded`；超长未完成语句在超过 48 KiB 时失败。 |
| 值对但路径变化仍失败 | 事件比较包含完整 `Path`，测试明确覆盖相同值但不同路径、数组索引和表层级的场景。 |

## 库 API

```rust
use toml_stream::{StreamParser, Event};

let mut parser = StreamParser::new();
let mut events = Vec::new();

for chunk in network_chunks {
    parser.push_into(chunk, &mut events)?;
}

parser.finish_into(&mut events)?;

for event in events {
    println!("{}..{} {:?} = {:?}", event.start, event.end, event.path, event.value);
}
```

也可以使用返回新事件向量的便捷方法：

```rust
let events = parser.push(chunk)?;
let final_events = parser.finish()?;
```

`Event` 结构为：

```rust
pub struct Event {
    pub start: u64,
    pub end: u64,
    pub path: Path,
    pub value: Value,
}
```

路径段使用带类型的枚举，避免把数组索引和名为 `"0"` 的键混在一起：

```rust
pub enum PathSegment {
    Key(Arc<str>),
    Index(usize),
}
```

例如 `[[products]]` 后 `name = "Hammer"` 的路径是
`[Key("products"), Index(0), Key("name")]`。

值类型包括：

- `Value::String(String)`
- `Value::Integer(i64)`
- `Value::Float(f64)`
- `Value::Boolean(bool)`
- `Value::DateTime(DateTime { kind, raw })`
- `Value::Array(Vec<Value>)`
- `Value::Table(Vec<(String, Value)>)`，内联表保持源顺序

错误类型包括 `Syntax`、`InvalidValue`、`DuplicateKey`、`TableConflict` 和
`LimitExceeded`。`push_into` 在报错前已经解析出的事件仍保留在调用方缓冲区中；
解析器进入失败状态，直到调用 `reset`。

## CLI

构建并解析文件，默认按 64 KiB 读取：

```bash
cargo run --release --bin toml-stream -- parse tests/fixtures/contract.toml
```

逐字节喂入并输出 JSON Lines：

```bash
cargo run --release --bin toml-stream -- parse \
  --chunk-size 1 tests/fixtures/contract.toml
```

从标准输入读取并输出 JSON 数组：

```bash
cat config.toml | ./target/release/toml-stream parse --json
```

每个 JSONL 事件形如：

```json
{"start":22,"end":23,"path":[{"key":"a"},{"index":0},{"key":"k"}],"value":{"type":"integer","value":1}}
```

解析失败时 CLI 向 stderr 输出一个 JSON 错误对象并以退出码 `2` 结束，例如：

```json
{"ok":false,"error":{"kind":"DuplicateKey","offset":6,"message":"duplicate key `a`"}}
```

## 性能基准

```bash
cargo run --release --bin toml-stream-bench -- \
  --bytes 100MB \
  --mode records \
  --rounds 5 \
  --chunk-size 65536 \
  --gate 120 \
  --check \
  --report artifacts/benchmark-report.json
```

支持 `records`、`scalars`、`comments` 和 `rich` 四种负载。报告包含每轮耗时、
MB/s 与 MiB/s、中位数、最佳值、事件数、framer 容量和进程 RSS。性能数字随机器、
CPU 竞争和输入形状变化，门禁以生成的 JSON 报告为准。

## 流式状态边界

词法 framer 是逐字节状态机，维护普通语法、单行字符串、字面量字符串、三引号字符串、
三引号收尾计数和注释状态。它只保存当前尚未形成完整语句的字节窗口、绝对 base 偏移、
扫描位置、字符串/注释状态和方括号深度。完整语句在字符串或聚合之外遇到换行时才交给
递归下降解析器。

因此，等待多行字符串或未闭合数组闭合再输出事件是明确允许的成本。单个未完成语句超过
`MAX_PENDING_BYTES`（48 KiB）会返回 `LimitExceeded`，不会继续无限缓冲。Schema 保存
冲突判定所需的表/键命名空间和指纹；重复数组表只增加计数并替换当前元素表，不保留全部
历史数组元素。

## 项目布局

- `src/frame.rs`：跨 chunk 的词法边界、注释/字符串状态和有界缓冲。
- `src/parser.rs`：TOML 语法、转义、数字/日期、数组和内联表解析。
- `src/schema.rs`：绝对键路径、表/数组表命名空间、重复与冲突检测。
- `src/value.rs`：事件值和时间类型。
- `src/error.rs`：稳定错误类型与绝对偏移。
- `src/bin/cli.rs`：JSON/JSONL 命令行入口。
- `src/bin/bench.rs`：多轮吞吐和 JSON 报告基准。
- `tests/streaming.rs`：分片等价、语义、错误偏移、命名空间和资源测试。
- `tests/fixtures/contract.toml`：覆盖题面形状的综合夹具。
- `acceptance.py`：`tomllib` 差分、CLI 分片、偏移和错误验收。
- `scripts/differential_fuzz.py`：确定性随机合法文档差分。
