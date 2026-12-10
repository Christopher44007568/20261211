# smiles-stream

零第三方依赖的 C++17 增量 SMILES 图解析器。它支持任意字节/字符切点、
环闭合编号复用、分支、芳香原子、同位素、电荷、氢数、原子类和立体标记，
并把语法解析状态与完整图存储分开。

## 快速验证

```bash
./run_tests.sh
```

该脚本会执行干净构建、1521 项 C++ 检查、Python CLI 端到端验收、
ASan/UBSan 测试，以及 120 MB 级吞吐和 64 KiB 状态门禁。

也可以单独构建和使用 CLI：

```bash
make

./build/smiles_cli parse --smiles 'C1CC(C(=O)[13N+]([O-])O)CC1' --pretty

printf 'c1ccc([C@@H](O)[14C](=O)[O-])cc1' | ./build/smiles_cli parse --chunk-size 1

./build/smiles_cli batch --file corpus.smi

./build/smiles_cli bench \
  --bytes 120000000 \
  --rounds 7 \
  --chunk-size 65536 \
  --gate-mbps 100 \
  --state-limit 65536 \
  --output artifacts/benchmark-report.json
```

`parse` 成功时输出包含 `counts`、`fingerprint` 和 `graph` 的 JSON。失败时
CLI 返回非零状态，并输出稳定错误码、绝对偏移和消息。

## 已覆盖的 SMILES 语法

- 无括号有机子集原子，包括 `B C N O P S F Cl Br I`。
- 括号原子中的同位素、元素符号、`@`/`@@`、`H` 计数、`+`/`-` 电荷、
  重复电荷符号、数字电荷和 `:atom_class`。
- 芳香原子 `b c n o p s`，括号芳香形式如 `[nH]`。
- 通配符 `*` 和 `[*]`。
- 单键、双键、三键、芳香键、未指定键，以及 `/`、`\` 方向键。
- 单数字环编号 `0` 到 `9` 和百分号两位编号 `%00` 到 `%99`。
- 环编号在闭合后可立即复用；同一编号的第一次出现打开槽位，第二次出现
  只连接当前原子与打开端点，不会保留旧连接。
- 嵌套括号分支和分支结束后的当前原子回退。
- `.` 多分子分隔。到达分隔符时若仍有未闭合环、未闭合分支或悬空键，
  解析器固定失败，不会把环状态带入下一个分子。
- 明显超过元素价态上限的显式键价和括号氢数会返回 `invalid_valence`。

## 任意切分一致性

核心 `StreamParser::feed(string_view)` 可以接收任意大小的分片。词法器只
保留一个尚未完成的短 token 残片，例如跨块的 `Cl`、`[13C]` 或 `%10`；
所有已经完整的 token 立即进入状态机。所有记录都保存相对完整输入的绝对
偏移，因此切点不会改变节点 ID、边端点、环端点或错误位置。

高层接口包括：

```cpp
#include "smiles/smiles.hpp"

using namespace smiles;

ParseResult whole = parse_smiles(input);
ParseResult fixed_chunks = parse_smiles_chunks(input, 16);
ParseResult chosen_cuts = parse_smiles_cuts(input, {3, 17, 42});
```

`tests/test_smiles.cpp` 对约 55 个有效和非法样例枚举每个二分切点，并比较
完整 JSON；同时比较 `1、2、3、7、16、64` 字节固定分片和确定性随机切点。
Python 验收还通过 CLI 对 37 个样例比较整串与 `--chunk-size 1/2/3/7/16/64/4096`
的标准输出。

## 库 API

```cpp
GraphCollector collector;
StreamParser parser(collector);

for (std::string_view chunk : chunks) {
    if (!parser.feed(chunk)) break;
}
bool ok = parser.finish();

if (ok) {
    const Graph& graph = collector.graph;
    // graph.atoms, graph.bonds, graph.rings, graph.molecules
} else {
    const ParseError& error = parser.error();
    // error.code, error.offset, error.message
}
```

`GraphCollector` 保存完整结果图，适合一次性解析和测试。`EventSink` 允许
调用方在解析过程中消费原子、键、环和分子事件而不保存图。CLI 基准使用只
计数的 `BenchmarkSink`，因此 120 MB 压测期间不累积节点和边。

`StreamParser::syntax_state_bytes()` 统计解析器对象、残片容量、分支栈容量
和 100 个固定环槽。最近一次 120,000,030 字节、64 KiB 分片基准中该值为
`6719` 字节，低于 `65536` 字节限制。该指标不包含调用方的结果图、输入
缓冲区或进程 RSS；CLI 基准进程 RSS 约 120 MB，主要来自为隔离计时而预生成
并复用的 120 MB 语料。

## 错误码

稳定错误码包括 `invalid_character`、`unknown_element`、
`invalid_bracket_atom`、`invalid_isotope`、`invalid_charge`、
`invalid_atom_class`、`unclosed_bracket`、`invalid_ring_number`、
`unclosed_ring`、`conflicting_ring_bond`、`empty_branch`、
`unclosed_branch`、`unexpected_close_paren`、`empty_component`、
`trailing_separator`、`open_ring_across_component`、
`multiple_bond_specifiers`、`bond_without_atom`、`ring_without_atom`、
`unexpected_eof`、`invalid_valence` 和 `token_too_long`。

## 验证证据

最近一次完整 `./run_tests.sh` 在共享 WSL 主机上通过：

- C++ 单元和切点测试：`1521 checks, 0 failures`。
- Python CLI 验收：`263` 项 CLI/分片检查通过，报告在
  [acceptance-report.json](reports/acceptance-report.json)。
- ASan/UBSan：`1521 checks, 0 failures`，无内存或未定义行为报告。
- 基准语料：`120000030` 字节，包含 46,956,531 个原子事件、
  43,826,097 个键事件、5,217,392 个环和 8,347,826 个分子。
- 最新独立基准复测：中位 `104.40 MB/s`，最佳 `109.64 MB/s`，
  最差轮次 `96.86 MB/s`，门禁为中位不低于 `100 MB/s`。
- 解析器活跃语法状态：`6719 bytes`，限制 `65536 bytes`。
  完整 JSON 见 [benchmark-report.json](reports/benchmark-report.json)；
  重新运行 `./run_tests.sh` 会刷新 `artifacts/benchmark-report.json`。

开发期间还使用临时 RDKit 轮子作为独立拓扑参照。`tools/rdkit_diff.py`
在检测到 RDKit 时比较 95 个有效 SMILES 的原子编号、元素、同位素、电荷、
显式氢、原子类和无边序边集合，结果为 `95/95` 一致；13 个非法样例全部被
本解析器拒绝，快照见 [rdkit-diff-report.json](reports/rdkit-diff-report.json)。
没有 RDKit 时该脚本自动跳过，交付和 `run_tests.sh` 不依赖 RDKit。

## 设计取舍

- 题目没有指定语言或接口，因此选择 C++17 和零第三方依赖，以满足吞吐和
  低状态目标，同时提供库 API、CLI 和标准库 Python 验收。
- 解析器保留输入中的显式键级和芳香写法，不执行完整 RDKit 式芳香化或
  Kekulé 重写。图连接和语法键型按 SMILES 源码语义稳定输出。
- 价态检查重点拒绝显式键序与括号氢数导致的确定溢出，例如五键碳和
  `C#C#C` 中六价碳。它不是完整的化学 sanitizer，不尝试推断所有隐式氢、
  自由基或共振形式。
- `Makefile` 默认使用 `-O3 -march=native` 以匹配验收主机。需要可移植
  构建时可以覆盖，例如 `make CXXFLAGS='-std=c++17 -O3 -Wall -Wextra'`。
- `artifacts/` 保存本机验证日志和 JSON 报告；重新运行
  `./run_tests.sh` 会重新生成核心证据。

## 文件布局

- [include/smiles/smiles.hpp](include/smiles/smiles.hpp)：公共数据结构、
  Sink、流式解析器和高层 API。
- [src/smiles.cpp](src/smiles.cpp)：词法、状态机、价态检查、JSON 和
  分片入口。
- [src/smiles_cli.cpp](src/smiles_cli.cpp)：`parse`、`batch` 和 `bench`
  命令。
- [tests/test_smiles.cpp](tests/test_smiles.cpp)：C++ 单元与穷举切点测试。
- [tests/acceptance.py](tests/acceptance.py)：外部 CLI 端到端验收。
- [tools/rdkit_diff.py](tools/rdkit_diff.py)：可选 RDKit 拓扑差分。
- [reports/](reports)：本次验证的 JSON 证据快照。
- [Makefile](Makefile) 和 [run_tests.sh](run_tests.sh)：构建与一键验证。
