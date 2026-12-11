# flacmeta-stream

零第三方依赖的 C11 FLAC 元数据块流式读取器。它把任意分片到达的 `fLaC`
元数据字节流解析为稳定的块记录，完整区分 `STREAMINFO`、`PADDING`、
`VORBIS_COMMENT` 和 `PICTURE`，并按每个块头声明的 24 位长度跨越未知块。
解析器不缓存完整文件，也不把未知块或图片载荷复制进状态；所有偏移都是相对
逻辑流首字节的绝对偏移。

## 需求对照

| 题面要求 | 实现方式 | 自动验证 |
| --- | --- | --- |
| 连续碎片到达，分片结果与完整文件一致 | 推送式状态机分别组装 magic、4 字节块头、32 位长度字段和跨块字符串；固定字段在分片边界保留 `u32` 组装状态 | C 测试用 1/2/3/5/7/13/64/257/4096 字节固定切点和 40 组随机切点比对完整富样本；Python 验收用 10 种 CLI 块大小和 stdin 比对 JSON |
| 区分流信息、Padding、注释和图片 | 类型 0 解码 34 字节 STREAMINFO 位域和 MD5；类型 1 按长度跳过；类型 4 按 LE 长度解析 vendor 和多组注释；类型 6 按 BE 长度解析 MIME、描述、图片参数和图片数据偏移 | `tests/test_flac_parser.c` 精确断言字段和偏移；`tests/acceptance.py` 用独立 Python 遍历器对账 |
| 块头长度和末块标记一致 | 块头固定 4 字节，首字节 `0x80` 为 last，低 7 位为类型，后 3 字节为正文长度；输出 `header_offset/body_offset/end_offset/last/declared_length` | 富样本 5 个块的全部边界常量断言；真实 12 MB FLAC 样本在 5 种块大小下 JSON 完全一致 |
| 多帧字符串和图片偏移一致 | Vorbis 字符串为 LE u32 长度加 UTF-8/原始字节；Picture 为 BE u32 长度字段序列；记录每个长度字段、字符串起点和图片数据起点 | 中文注释、空注释、含换行注释、中文图片描述和 32 字节图片均有精确偏移断言 |
| 未知块不破坏后续边界 | 除四种已知块外，类型 2/3/5/7–126/127 及未来类型都进入 `BODY_SKIP`，只按声明长度推进；载荷中即使出现 `fLaC` 或伪块头也不会被重新解释 | 未知块载荷内嵌 `fLaC` 和伪头，随后的 Padding/图片边界仍正确；3 万次随机模糊和 1000 次变异压测无崩溃 |
| 完整元数据块可稍后提交 | `flac_parser_feed()` 可按任意字节边界重复调用；整数、固定正文和长度前缀字符串都跨调用续接，`flac_parser_finish()` 标记 EOF | 逐字节和随机分片测试；ASan/UBSan 全量回归 |
| 长度超界稳定失败 | 块正文在 EOF 未完成返回 `BlockLengthOutOfBounds`；Vorbis/Picture 子长度超过当前块剩余字节返回对应长度错误；错误带稳定 code、name 和绝对 offset | 截断点矩阵、超大 24 位块长、vendor/comment/picture 长度越界用例 |
| 末块重复稳定失败 | 默认 `strict_metadata_eof=true` 时，最后一个带 last 标记的块完成后若继续出现块头，返回 `DuplicateLastBlock`，偏移指向下一块头 | 构造首块即 last 后追加块，断言退出码 2、错误名和 offset 42 |
| 索引越界稳定失败 | Vorbis comment count 按“每条至少 4 字节长度前缀”做边界检查；comment/picture 长度逐项检查 | `count=1000000` 和超长 comment/picture 用例 |
| 同块数但图片偏移变化不能通过 | JSON 报告包含所有绝对偏移；验收构造块数均为 5、Padding 长度 64/128 的两个样本，断言图片数据偏移 `291 != 355`，规范化 JSON SHA-256 不同 | `tests/acceptance.py::offset_variant_*` |
| 吞吐至少 300 MB/s | 大载荷跳过为 O(1) 游标推进，热路径不逐字节扫描；基准用 64 MiB 确定性混合 Padding/未知块和 64 KiB 喂入块 | `make bench` / `tests/acceptance.py` 写 `artifacts/benchmark-report.json`，中位门禁 300 MB/s |
| 附加状态小于 64 KB | 核心解析器对象 `sizeof(flac_parser_t)=672` 字节；没有随块数增长的内部数组，大载荷不缓存。`flac_parser_state_bytes()` 和基准报告强制 `<65536` | C 断言和基准 `state_passed` |

## 一键验证

```bash
./run_tests.sh
```

脚本会设置本机工具链路径，执行干净构建、5895 项 C 断言、静态链接的
ASan/UBSan 回归、160 项 Python 端到端检查和 64 MiB 性能/状态门禁。日志和
机器可读报告写入 `artifacts/`：

- `artifacts/test.log`：普通 C11 测试结果。
- `artifacts/asan.log`：AddressSanitizer + UndefinedBehaviorSanitizer 结果。
- `artifacts/acceptance-report.json`：Python 验收逐项结果。
- `artifacts/benchmark-report.json`：吞吐、轮次、解析器状态和门禁结果。

也可以分步运行：

```bash
make all
./build/flacmeta_tests
make test-asan
python3 tests/acceptance.py
make bench
```

## CLI

解析元数据片段并输出 JSON：

```bash
./build/flacmeta check rich.flac --chunk-size 4096
cat rich.flac | ./build/flacmeta check - --chunk-size 37
./build/flacmeta check rich.flac --format text
./build/flacmeta check rich.flac --report artifacts/report.json
```

默认模式把输入视为“连续元数据块流”。因此最后一个 last 块之后若还有字节，
会按重复/越界元数据稳定失败，这正是题目要求的碎片流语义。

对于末尾包含真实 FLAC 音频帧的完整 `.flac` 文件，使用 `--full-file`。解析器
在最后一个元数据块终点停止，忽略后续音频：

```bash
./build/flacmeta check /path/to/real.flac --full-file
```

性能基准：

```bash
./build/flacmeta bench \
  --bytes 67108864 \
  --chunk-size 65536 \
  --rounds 5 \
  --warmup 1 \
  --gate-mbps 300 \
  --report artifacts/benchmark-report.json
```

解析失败时 JSON 输出到 stdout，CLI 退出码为 `2`：

```json
{"ok":false,"error":{"code":11,"name":"DuplicateLastBlock","offset":42,"message":"block type 1 at offset 42 follows last-block marker"}}
```

## JSON 偏移契约

每个块包含：

- `index`：从 0 开始的块序号。
- `type` 和 `type_name`。
- `last`：块头 last-block 标记。
- `length`：块头中声明的正文长度，不包含 4 字节块头。
- `header_offset`：块头首字节绝对偏移。
- `body_offset = header_offset + 4`。
- `end_offset = body_offset + length`。

STREAMINFO 输出 `min/max_block_size`、`min/max_frame_size`、`sample_rate`、
`channels`、`bits_per_sample`、`total_samples` 和 `md5_hex`。

Vorbis 输出 vendor 和 comments 的 `offset/length/text/hex`。偏移指向长度前缀
之后的字符串首字节。Picture 输出全部 BE 字段偏移、MIME/描述字符串偏移、
`image_length` 和 `image_data_offset`。因此仅比较块数或可见文本无法掩盖
布局变化，改变前置 Padding 长度导致图片平移时，报告和规范化哈希都会变化。

## C API

```c
#include "flacmeta/flacmeta.h"

flac_sink_t sink = {0};
sink.user_data = &my_state;
sink.on_block_header = my_block_header;
sink.on_streaminfo = my_streaminfo;
sink.on_vorbis_vendor = my_vendor;
sink.on_vorbis_comment = my_comment;
sink.on_picture = my_picture;
sink.on_block_end = my_block_end;
sink.on_complete = my_complete;

flac_options_t options;
flac_options_default(&options);
/* options.strict_metadata_eof = false; 可用于完整 FLAC 文件前缀。 */

flac_parser_t *parser = flac_parser_create(&options, &sink);
while ((n = read_some_chunk(buffer, sizeof(buffer))) > 0) {
    flac_status_t status = flac_parser_feed(parser, buffer, n);
    if (status != FLAC_OK) {
        const flac_error_t *error = flac_parser_error(parser);
        fprintf(stderr, "%s at %llu: %s\n",
                flac_status_name(error->code),
                (unsigned long long)error->offset, error->message);
        flac_parser_destroy(parser);
        return 1;
    }
}
flac_status_t status = flac_parser_finish(parser);
flac_parser_destroy(parser);
```

回调中的字符串和 picture 指针只在回调期间有效，需要长期保存时由调用方复制。
核心解析器不保留全部块列表；需要报告时可在回调中流式写入 JSON 或自行记录。

稳定错误码包括 `InvalidMagic`、`TruncatedStream`、
`BlockLengthOutOfBounds`、`InvalidStreaminfoLength`、
`FirstBlockNotStreaminfo`、`DuplicateStreaminfo`、
`VorbisLengthOutOfBounds`、`PictureLengthOutOfBounds`、
`IndexOutOfBounds`、`DuplicateLastBlock` 和 `MissingLastBlock`。

## 工程结构

```text
include/flacmeta/flacmeta.h   公共 C11 API、模型、错误码和 sink
src/flac_parser.c             跨分片状态机、FLAC 字段解码和边界检查
src/flac_cli.c                check/text/JSON/stdin 和 bench 命令
tests/test_flac_parser.c       5895 项 C 断言、分片、错误和模糊测试
tests/acceptance.py           夹具生成、独立参考遍历、CLI 矩阵和门禁
Makefile                      普通构建、ASan/UBSan、测试和基准目标
run_tests.sh                  一键完整验证
artifacts/                    机器可读报告和日志
```

最近一次完整验证在 Ubuntu 24.04、GCC 13 包装工具链上完成。基准报告记录的
解析器固定状态为 `672` 字节，低于 `65536` 字节限制；64 MiB 负载的中位帧导航
吞吐远高于 `300 MB/s` 门禁。不同 CPU、负载和编译器优化会改变计时，验收脚本
始终在当前机器重新测量并执行硬门禁。
