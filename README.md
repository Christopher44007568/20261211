# ubbp

零第三方依赖的 C11 Unicode 文本流解析器，同时处理 UTF-8 半码点、嵌套括号、
嵌入双向控制符、孤立控制指令和截断尾部。解析器只维护流式状态，不缓存整段输入；
任意切块序列经过同一个状态机，最终括号端点、文本方向区间、控制状态和错误位置
与一次性解析一致。

## 需求对照

| 要求 | 实现方式 | 验证 |
| --- | --- | --- |
| 半码点和任意分块 | 逐字节 UTF-8 解码器保存引导字节、已收续字节和起始坐标；块边界不影响状态 | C 测试对多个夹具枚举 1..128 字节切点、大块和 20 组随机切块；Python 端到端使用 10 种固定块大小和一次大区块 |
| 嵌套括号和精确端点 | 按括号种类维护严格栈，闭括号只匹配栈顶同类括号；配对在闭括号到达时才发布 | 嵌套、33 种 Unicode 括号、300 组随机属性用例和 250 个 Python 随机参考用例 |
| 孤立括号不静默配对 | 空栈闭括号、类型错配闭括号和 EOF 未闭合开括号都进入 `orphans` 与 `diagnostics`，不按数量凑对 | `tests/test_ubbp.c`、`tests/acceptance.py` 和独立 Python 栈模型逐项比对 |
| 嵌入双向控制 | 支持 LRE/RLE/LRO/RLO/PDF 与 LRI/RLI/FSI/PDI；每个压栈帧保存进入前方向，弹出时恢复 | RLO/PDF、RLI/PDI、FSI 首强字符、孤立 PDF/PDI 和未闭合控制测试 |
| 控制结束不遗留方向 | PDF/PDI 成功弹栈后，当前方向取新栈顶或基础方向；孤立弹出不改状态 | JSON 中 `direction_before/after` 与方向区间端点断言 |
| 截断尾部和错误位置 | 不完整 UTF-8 序列在 `finish` 时报告起始码点/字节偏移；非法 UTF-8 在首个坏序列处停止 | 逐前缀截断、`0xFF`、非法续字节、代理区编码和四字节截断测试 |
| 分块与整串一致 | 所有喂入路径共用 `ubbp_feed`；规范 JSON 包含完整语义结果，不包含块大小 | C 用例直接比较规范 JSON；Python 通过 CLI 比较不同 `--chunk-size` 的 JSON |
| 吞吐 ≥ 80 MB/s | 热路径为 O(字节数)，查找表为 O(1)，事件回调可使用零留存计数 sink | 128 MiB、7 轮正式基准中位 388.21 MB/s，最佳 407.39 MB/s |
| 单流状态 < 64 KB | `ubbp_state_bytes()` 统计解析器、UTF-8 状态和栈容量；确定性基准负载高水位 928 字节 | `artifacts/benchmark-report.json` 的 `memory_passed=true` |

## 支持的括号

解析器内置 33 对括号，包括 ASCII `()[] {}`、全角和 CJK 括号、角括号、数学括号、
小括号变体和尖引号。完整列表由 `tools/generate_tables.py` 从 Python `unicodedata`
生成到 `src/ubbp_generated_tables.h`。生成表头文件已提交，正常构建不需要 Python。

坐标有两套：

- `offset` / `char_offset`：从零开始的 Unicode 码点序号。
- `byte_offset`：从零开始的 UTF-8 字节偏移。

配对记录中的 `open` 和 `close` 分别指向两个括号字符本身；`range.end_offset`
和 `range.end_byte` 是闭括号之后的排他边界。方向区间同样使用排他结束坐标。

## 双向控制语义

| 码点 | 名称 | 行为 |
| --- | --- | --- |
| `U+202A` LRE | 左到右嵌入 | 压入格式栈，方向 LTR |
| `U+202B` RLE | 右到左嵌入 | 压入格式栈，方向 RTL |
| `U+202D` LRO | 左到右覆盖 | 压入格式栈，方向 LTR |
| `U+202E` RLO | 右到左覆盖 | 压入格式栈，方向 RTL |
| `U+202C` PDF | 结束格式/覆盖 | 弹出栈顶格式帧并恢复其进入前方向 |
| `U+2066` LRI | 左到右隔离 | 压入隔离栈，方向 LTR |
| `U+2067` RLI | 右到左隔离 | 压入隔离栈，方向 RTL |
| `U+2068` FSI | 首强方向隔离 | 先标记 `auto`，遇到隔离区内首个 L/R/AL 强字符后解析方向 |
| `U+2069` PDI | 结束隔离 | 弹出栈顶隔离帧并恢复其进入前方向 |

PDF 只接受栈顶的格式/覆盖帧，PDI 只接受栈顶的隔离帧。错序或空栈弹出会产生
`unmatched_pdf` 或 `unmatched_pdi` 诊断，解析器不会因此清空已有方向栈。
EOF 时仍未闭合的括号和控制指令会分别产生 `unclosed_bracket` 与
`unclosed_direction_control` 诊断。

FSI 的首强字符分类表同样由 Unicode 数据生成。若 FSI 到 EOF/PDI 都没有遇到强
字符，其方向保持 `auto`，不会被误写成 LTR 或 RTL。

## 构建和验证

```bash
./run_tests.sh
```

该脚本依次执行干净构建、C 单元/属性测试、Python 独立参考验收和正式性能内存门禁，
并写出 `artifacts/acceptance-report.json` 与 `artifacts/benchmark-report.json`。

也可以分步运行：

```bash
make all
./build/test_ubbp
python3 tests/acceptance.py
make bench
```

根目录的 `acceptance.py` 是 Python 验收套件的兼容入口。

## CLI

```bash
# 解析文件并输出紧凑 JSON
./build/ubbp parse --file examples/sample.txt

# 从标准输入读取，强制 1 字节切块，验证极端分块
cat examples/sample.txt | ./build/ubbp parse --chunk-size 1

# 输出缩进 JSON
./build/ubbp parse --file examples/sample.txt --pretty
```

`--chunk-size` 支持纯字节数和 `K`、`M`、`G` 后缀。CLI 内部按该大小循环喂入同一
解析器；默认块大小为 64 KiB。

CLI 退出码：

- `0`：没有致命 UTF-8 错误，也没有括号/控制诊断。
- `2`：存在解析诊断、非法 UTF-8 或截断尾部。
- `1`：参数、文件打开、读取或内存错误。

JSON 报告包含 `input`、`counts`、`parser_state_bytes`、`error`、`pairs`、
`orphans`、`controls`、`text_ranges`、`fsi_resolutions` 和 `diagnostics`。
`text_ranges` 是按当前控制方向切分的文本区间，每条包含 `direction` 和排他坐标。
最终 `pairs` 按开括号码点位置排序；流式事件回调仍在闭括号到达时立即收到配对事件。

## C API

```c
#include "ubbp.h"
#include "ubbp_report.h"

ubbp_parser *parser = ubbp_parser_new(NULL);
ubbp_report *report = ubbp_report_new();

for (;;) {
    size_t n = fread(buffer, 1, sizeof(buffer), input);
    if (n == 0) break;
    ubbp_status status = ubbp_feed(parser, buffer, n,
                                   ubbp_report_callback, report);
    if (status != UBBP_OK) break;
}
ubbp_finish(parser, ubbp_report_callback, report);

ubbp_report_set_totals(report, ubbp_bytes_received(parser),
                       ubbp_code_points(parser));
ubbp_report_sort_pairs(report);
ubbp_report_write_json(stdout, report, ubbp_state_bytes(parser),
                       ubbp_parser_error(parser), 1);

ubbp_report_free(report);
ubbp_parser_free(parser);
```

高性能消费方可以实现自己的 `ubbp_event_callback`，只计数或转发事件，不创建
`ubbp_report`。解析器本身不保存历史文本或已发布配对；配对栈只保存等待闭合的
开括号，控制栈只保存未结束的方向作用域。

## 性能和内存证据

正式基准命令：

```bash
./build/ubbp-bench --blocks 2048 --chunk 65536 --runs 7 \
  --json artifacts/benchmark-report.json
```

负载是 134,217,728 字节的确定性混合文本，包含 ASCII、中文、阿拉伯文、希伯来文、
多种嵌套括号以及完整的 RLE/PDF、RLI/PDI、FSI/PDI 控制序列。计时覆盖
`ubbp_feed` 和计数回调，不包含数据生成。当前共享容器中的正式结果为：

```text
median 388.208 MB/s (370.224 MiB/s)
best   407.390 MB/s
parser_state_bytes_max 928
throughput_passed true
memory_passed true
```

基准程序以中位吞吐 `>= 80,000,000 bytes/s` 和解析器状态 `< 65,536 bytes`
作为硬门禁，失败时返回非零。机器负载会造成波动；正确性和分块等价测试不依赖
性能数值。

内存指标的边界是解析器拥有的可变状态，包括 `sizeof(ubbp_parser)`、UTF-8 解码
状态和当前栈容量，不包括调用方输入缓冲、回调接收方保存的报告或进程运行时库。
精确配对任意深嵌套时，等待闭合的开括号必须保留到闭括号出现，因此括号栈随嵌套
深度线性增长；5000 层嵌套的正确性测试通过。正式内存门禁使用浅嵌套、高事件密度
的确定性吞吐负载，其状态高水位为 928 字节。

## 目录

```text
include/ubbp.h             流式解析器 ABI、事件和枚举
include/ubbp_report.h      JSON 报告收集器
src/ubbp.c                 UTF-8 解码、括号栈、双向控制栈和事件状态机
src/report.c               动态报告与确定性 JSON 序列化
src/workload.c             性能基准的确定性 Unicode 负载
src/cli.c                  ubbp 命令行
src/bench.c                吞吐、状态内存和 JSON 门禁
src/ubbp_generated_tables.h 生成的括号/强方向查找表
tests/test_ubbp.c          C 单元、分块等价和随机属性测试
tests/reference_model.py   独立 Python 栈语义参考
tests/acceptance.py        CLI 端到端和随机参考验收
tools/generate_tables.py   Unicode 表生成器
run_tests.sh               一键构建、测试、验收和基准
examples/sample.txt        包含中文、阿拉伯文、控制符和嵌套括号的示例
```
