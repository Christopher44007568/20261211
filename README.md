# plystream

`plystream` 是一个零第三方依赖的 C++17 严格 PLY 网格解析器。它直接读取 PLY 头段、标量顶点属性、变长列表和面索引，支持 ASCII、小端二进制和大端二进制三种 PLY 1.0 编码。

解析器使用固定缓冲顺序读取文件，不把完整 PLY 文件或完整网格放入解析器状态。它按头段声明的类型宽度和列表长度推进记录，校验元素数量、EOF、尾部字节和所有顶点到面的索引边界，并输出稳定的结构化报告与语义指纹。

## 一键验证

```bash
./run_tests.sh
```

脚本会以 `-Wall -Wextra -Wpedantic -Werror` 构建 C++ 测试和 CLI，运行 9 组 C++ 解析测试、6 组 Python CLI 验收测试，然后生成约 135 MB 的确定性 PLY 基准文件并执行 200 MB/s 门禁。完整输出写入 `artifacts/run-tests.log`，基准 JSON 写入 `artifacts/benchmark-report.json`。

最近一次干净构建后的本机门禁记录为 135,000,313 字节负载、7 次计时加 1 次预热，中位吞吐 `652.50 MB/s`，最佳 `655.85 MB/s`，解析器流状态高水位 `66,953` 字节，低于 1 MiB 限制。不同 CPU、磁盘缓存和并发负载会使数值变化，验收脚本始终按当前机器重新测量并执行固定门禁。

## 需求覆盖

| 题面要求 | 实现方式 | 自动验证 |
| --- | --- | --- |
| 全新读取头段 | 逐行解析 `ply`、`format`、`comment`、`obj_info`、`element`、`property`、`end_header`，记录头段结束绝对偏移，接受 LF 和 CRLF | `test_ply_parser.cpp`、`tests/acceptance.py` |
| 元素数量一致 | 按每个 `element` 声明的 count 解析全部记录。二进制固定宽度块先用文件大小做溢出和剩余字节检查，结束后拒绝未声明尾部数据 | 数量放大、尾部追加和截断用例 |
| 属性类型正确 | 支持 `char/int8`、`uchar/uint8`、`short/int16`、`ushort/uint16`、`int/int32`、`uint/uint32`、`int64`、`uint64`、`float/float32`、`double/float64` | LE/BE/ASCII 同值指纹一致性测试 |
| 列表长度正确 | 先读取声明的 count 类型，拒绝负长度和越界计数，再逐项读取列表元素 | 列表截断、face 列表和 4000 个面的跨缓冲测试 |
| 未知属性按宽度跨越 | Schema 驱动，不硬编码 `x/y/z` 或固定网格布局。未知属性名仍按其声明类型宽度消费，未知列表按 count 和 item 类型消费 | 插入 `unknown_byte`、`unknown_float` 等属性后检查后续 `custom` 和面索引 |
| 头段与数据不错位 | 只在精确的独立 `end_header` 行后切换到数据解析。内部缓冲保留已预读字节，不重新扫描或猜测下一条头字段 | CRLF、小缓冲、未知属性和变异测试 |
| 二进制端序 | 按 `binary_little_endian` 或 `binary_big_endian` 解码所有多字节值和浮点位模式 | 同一网格的 LE、BE、ASCII 数据指纹相同 |
| 顶点到面边界 | 找到 `vertex` 元素 count 后，对 `face` 等元素中的 `vertex_indices`、`vertex_index`、`vertex_ids`、`indices` 列表逐项检查 `0 <= index < vertex_count`，拒绝负索引 | 索引 `3` 对 3 个顶点返回 `FaceIndexOutOfBounds` |
| 面索引变化可发现 | 默认计算规范化数据指纹和仅覆盖面索引的 64 位混合指纹。CLI 可输出 `--emit-faces` 精确数组 | 相同顶点数下 `[0,1,2]` 与 `[2,0,1]` 指纹和数组均不同 |
| 数量超界、列表截断、端序变异固定失败 | 所有错误返回稳定 code、message 和绝对 offset，CLI 以退出码 2 输出 JSON 错误 | Python 验收逐个断言错误码 |
| 速度与单流资源 | 64 KiB 复用读缓冲、内联定宽解码、热路径无逐记录堆分配。基准统计解析器 buffer 加 Schema 记账并强制低于 1 MiB | `run_tests.sh` 性能门禁 |

## CLI

### 检查 PLY

```bash
./build/plystream check mesh.ply
./build/plystream check mesh.ply --emit-faces
./build/plystream check mesh.ply --text --buffer-kib 64
```

默认输出 JSON 报告，包含格式、头段偏移、元素和属性 Schema、记录与列表计数、面索引 min/max、边界检查状态、语义指纹和流状态字节数。`--emit-faces` 会额外收集并输出面索引数组，适合小型夹具和差分验证。处理超大网格时不要启用该选项，因为它会保存全部面数组。

解析失败时输出如下形式并返回退出码 `2`。

```json
{"ok":false,"error":{"code":"FaceIndexOutOfBounds","message":"face index 3 is outside vertex count 3","offset":128}}
```

稳定错误码包括 `MissingEndHeader`、`UnknownEncoding`、`InvalidElementCount`、`UnknownPropertyType`、`TruncatedData`、`InvalidNumericValue`、`NegativeListCount`、`ElementBlockExceedsFile`、`FaceIndexOutOfBounds` 和 `TrailingData`。

### 性能基准

解析已有文件：

```bash
./build/plystream bench --path build/benchmark.ply --runs 7 --warmup 1 \
  --gate-mbps 200 --report artifacts/benchmark-report.json
```

生成确定性大文件并基准：

```bash
./build/plystream bench \
  --generate build/benchmark.ply \
  --vertices 3000000 --faces 6000000 \
  --runs 7 --warmup 1 \
  --gate-mbps 200 \
  --report artifacts/benchmark-report.json
```

基准计时只覆盖 `parse_file`，不包含文件生成和报告写入。门禁同时检查中位吞吐和 `stream_state_bytes < 1 MiB`。

## C++ 库 API

```cpp
#include "plystream/plystream.hpp"

using namespace plystream;

ParseResult result = parse_file("mesh.ply");

for (const Element& element : result.header.elements) {
    std::cout << element.name << ' ' << element.count << '\n';
    for (const Property& property : element.properties) {
        if (property.is_list) {
            std::cout << "list " << property.name << '\n';
        } else {
            std::cout << property.name << ' ' << type_name(property.value_type) << '\n';
        }
    }
}

std::cout << result.stats.face_index_count << '\n';
std::cout << result.stats.face_index_fingerprint << '\n';
```

需要逐项消费记录时实现 `RecordSink`，并重写 `on_header`、`on_scalar`、`on_list_begin`、`on_list_item`、`on_list_end` 和 `on_element_end` 等回调。回调中的 `Value` 只在回调期间有效。默认解析器已经维护计数、边界检查和指纹，因此仅做校验或高性能计数时可以传入 `nullptr`。

也可以使用 `parse_memory(data, size)` 解析内存夹具。生产文件路径使用 `parse_file`，内部通过 `FILE*` 和固定缓冲顺序读取。

## 工程结构

```text
include/plystream/plystream.hpp   公共数据模型、错误、Sink 和解析入口
src/ply_parser.cpp                头段、ASCII、二进制端序、列表和边界校验
src/ply_cli.cpp                   check 与 bench 命令、JSON 输出和基准生成器
tests/test_ply_parser.cpp         C++ 断言测试与变异用例
tests/acceptance.py               独立 Python 夹具生成和 CLI 端到端验收
run_tests.sh                      构建、测试、性能和资源门禁
artifacts/benchmark-report.json    最近一次基准报告
artifacts/run-tests.log            最近一次一键验证完整日志
artifacts/sanitizer-report.log     ASan/UBSan 测试与 3 万次变异压测记录
```

## 验证边界

该项目实现并验证 PLY 1.0 的解析、严格结构校验、端序转换读取和面索引边界检查，不包含网格渲染、格式转换或几何修复。默认指纹是用于变化检测的确定性 64 位混合摘要，不是密码学哈希。`stream_state_bytes` 统计解析器复用缓冲和头段 Schema 记账，不代表整个进程的 RSS。基准报告同时记录 `max_rss_kib` 作为进程级参考。
