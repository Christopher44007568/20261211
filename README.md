# bencode-stream

从零实现的 C++17 Bencode 数据流解析器。核心是显式状态机和迭代容器栈，不使用递归下降，也不依赖第三方库。它同时提供增量 `StreamParser`、有序值树 `TreeBuilder`、命令行 JSON 工具和性能/内存门禁。

## 需求对照

| 要求 | 实现与验证 |
| --- | --- |
| 负整数、大整数 | 支持 `i-42e`、`i-9223372036854775808e`、int64 边界和超出 int64 的十进制文本；严格模式拒绝 `i01e`、`i-0e` 等非规范前导零。 |
| 二进制字符串 | 字符串按原始字节保存，不解码 UTF-8；JSON 同时输出 `data_b64` 和 `data_hex`，可保留 NUL、`0xff` 等任意字节。 |
| 列表、字典和嵌套 | 显式栈处理 `l...e`、`d...e`，默认最大深度 2048，可通过 `--max-depth` 或 `Options::max_depth` 调整；超限返回 `depth_limit` 和触发位置。 |
| 重复键不覆盖 | 字典模型是 `entries` 有序数组，重复键保留为两个独立条目，第二个条目标记 `duplicate=true`，并在 `duplicate_keys` 中记录两组范围。默认保留；`--reject-duplicates` 或 `Options::reject_duplicate_keys=true` 时返回 `duplicate_key`。 |
| 字典顺序检查 | 每个新键按原始字节与上一个键比较；逆序返回 `dict_key_order`，错误偏移指向当前键编码起点。重复但相等的键在默认模式下通过非递减检查并保留。 |
| 各种分块一致 | 同一解析内核接受任意 `feed` 切点。C++ 测试覆盖 10 种固定块大小、40 组随机切点和每个两字节切点；Python 验收对 132 个样本执行 552 次 CLI 分块对账。 |
| 值树、键顺序、原始范围一致 | 每个节点和键都有半开绝对范围 `[begin,end)`。分块结果与一次性解析的确定性 JSON 完全相同；Python 独立参考实现逐节点比较类型、字节、整数文本、顺序和范围。 |
| 错误位置一致 | 错误对象包含稳定 `code` 和绝对 `offset`。截断 EOF 的偏移等于已输入字节数；首个非法字节、顺序错误、重复键和尾随数据都指向首个问题位置。测试覆盖 26 个固定错误用例、全部前缀截断、80 个随机截断和 60 个变异样本。 |
| 截断尾部 | 输入结束时若整数、长度、字符串载荷或容器未完成，返回对应截断错误；完整根值后的任何字节返回 `trailing_data`，不会被当作第二个对象。 |
| 吞吐 ≥ 250 MB/s | 最终一键验证报告中，70,749,599 字节混合有序字典负载 5 轮中位为 492.904 MB/s，67,108,873 字节单二进制串负载中位为 1178.567 MB/s；开发期较空闲轮次曾分别达到约 931 和 2482 MB/s。所有门禁轮次均高于 250 MB/s，报告见 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)。 |
| 活跃容器状态 < 128 KB | 2048 层开放列表的紧凑栈状态实测 98,304 字节（96 KiB），报告见基准 JSON 的 `memory` 字段。已完成值树属于输出数据，不计入解析器开放容器栈状态。 |
| 不能无界递归 | 解析器没有递归调用；容器深度由 `std::vector<Frame>` 和可配置上限控制。ASan/UBSan 全量测试通过。 |

## 构建与一键验证

环境要求 g++ 或 clang++ 支持 C++17，以及 Python 3.10+ 用于独立验收。项目没有第三方运行时依赖。

```bash
bash run_tests.sh
```

该脚本会干净构建、运行 162,232 项 C++ 断言，并执行 Python 独立差分验收和性能门禁。日志位于 `artifacts/`。

也可以分步执行：

```bash
make all
./build/test_bencode
python3 tools/acceptance.py
./build/bencode-bench --rounds=5 --gate-mbps=250 --output=artifacts/benchmark-report.json
```

内存安全检查可使用：

```bash
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
  -Iinclude tests/test_bencode.cpp src/bencode.cpp -o build/test_bencode_asan
./build/test_bencode_asan
```

## CLI

解析文件并输出紧凑 JSON：

```bash
./build/bencode parse artifacts/sample.bencode
./build/bencode parse artifacts/sample.bencode --pretty
cat artifacts/sample.bencode | ./build/bencode parse - --chunk-size=1
./build/bencode parse file.bencode --chunk-size=4096 --max-depth=4096
./build/bencode parse duplicate.bencode --reject-duplicates
```

解析成功时退出码为 0；结构错误输出 JSON 错误对象并以退出码 2 结束；无法打开文件返回 66。

JSON 中字符串节点形如：

```json
{
  "type": "string",
  "range": {"begin": 4, "end": 10},
  "length": 4,
  "data_b64": "AAEC/w==",
  "data_hex": "000102ff"
}
```

字典条目保持源顺序和重复项：

```json
{
  "key_b64": "YQ==",
  "key_hex": "61",
  "key_range": {"begin": 10, "end": 13},
  "duplicate": true,
  "value": {"type": "integer", "integer_text": "-42", "integer": -42, "...": "..."}
}
```

错误输出示例：

```json
{"ok":false,"error":{"code":"dict_key_order","offset":7,"path":"","message":"dictionary keys are not sorted by raw byte order"}}
```

稳定错误码包括 `empty_input`、`unexpected_eof`、`invalid_byte`、`invalid_integer`、`invalid_string_length`、`string_truncated`、`depth_limit`、`dict_key_not_string`、`dict_key_order`、`duplicate_key`、`dict_value_expected`、`unexpected_end_marker` 和 `trailing_data`。

## C++ API

一次性解析：

```cpp
#include "bencode/bencode.hpp"

bencode::Options options;
options.max_depth = 4096;
options.reject_duplicate_keys = false;

bencode::ParseResult result = bencode::parse_bytes(data.data(), data.size(), options);
if (!result.ok) {
    std::cerr << result.error.code_name() << " at " << result.error.offset << '\n';
    return;
}

const bencode::Value& root = result.document.root;
for (const bencode::DictEntry& entry : root.entries) {
    // entry.key is raw binary key; entry.key_range and entry.value.range are absolute.
}
```

任意分块增量解析：

```cpp
bencode::TreeBuilder builder;
bencode::StreamParser parser(bencode::Options{}, &builder);

for (const std::string& chunk : chunks) {
    if (!parser.feed(chunk)) {
        // parser.error() contains stable code and absolute offset.
        break;
    }
}
if (parser.finish()) {
    bencode::Document document = builder.take_document();
}
```

不构建树时可以实现 `bencode::EventSink`，接收整数、字符串、容器开始/结束和字典键事件。所有事件范围都相对于完整逻辑输入。

## 目录

```text
include/bencode/bencode.hpp   公共模型、错误、增量解析器、树构建器和 JSON API
src/bencode.cpp                显式状态机、容器栈、顺序检查、树构建和 JSON
src/cli.cpp                    bencode parse 命令行
src/bench.cpp                  混合字典/大二进制串吞吐与活跃栈内存门禁
tests/test_bencode.cpp        162,232 项断言，含分块等价、错误偏移、深度和随机语料
tools/acceptance.py            独立 Python 参考实现、CLI 差分、变异/截断和性能门禁
Makefile                       构建、测试和基准目标
run_tests.sh                   一键干净构建、单元测试和验收
artifacts/                     测试日志、验收报告和基准 JSON
PROJECT_BRIEF.md               跨阶段项目简报
```

## 设计边界

- 解析器只接受一个完整 Bencode 根值；根值后的字节是尾随数据，不会尝试解析下一个对象。
- 默认保留重复键，因为题目明确要求重复键不能悄悄覆盖；需要规范严格性时可启用拒绝策略。
- 字典顺序按键的原始字节比较，不按 UTF-8 解码后的文本或编码长度前缀比较。
- 已完成值树会保存全部节点和原始字节副本，这是“值树和原始范围一致”的输出成本；`active_container_bytes()` 只统计开放容器帧和超长键的额外容量。
- 性能数字来自当前 WSL2 Ubuntu 24.04、g++ 13.3、AMD Ryzen 7 9700X、16 逻辑核环境；共享机器负载会造成波动，验收使用多轮中位数和固定 250 MB/s 门禁。
