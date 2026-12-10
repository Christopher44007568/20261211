# 项目简报：Bencode 数据流解析器（UID 5-0037）

## 目标与范围

在空仓库中从零交付无第三方依赖的 Bencode 数据流解析器。硬约束包括负整数、二进制字符串、列表、字典、重复键、深度、截断尾部、任意分块等价、绝对范围和错误位置一致、重复键保留、字典字节序检查、250 MB/s 吞吐和低于 128 KiB 的活跃容器状态。

## 目录与职责

- `include/bencode/bencode.hpp`：`Value`、`Document`、`Error`、`Options`、`StreamParser`、`TreeBuilder`、JSON 接口。
- `src/bencode.cpp`：增量状态机、紧凑容器栈、整数/长度校验、字典排序与重复策略、事件到值树的构建、Base64/Hex/JSON。
- `src/cli.cpp`：`bencode parse` 文件或标准输入入口，支持分块大小、深度、重复键策略和 Pretty JSON。
- `src/bench.cpp`：混合有序字典和约 64 MiB 单二进制串两类负载，输出多轮吞吐和 2048 层开放栈状态。
- `tests/test_bencode.cpp`：C++ 契约测试和随机/切点等价测试。
- `tools/acceptance.py`：独立 Python 参考解析器、CLI 差分、截断/变异和性能门禁。
- `run_tests.sh`：干净构建、C++ 测试、Python 验收。

## 主要数据流

调用方把任意 chunk 传给 `StreamParser::feed`。解析器按 `ValueStart / IntegerBody / StringLength / StringPayload` 状态处理字节，用 `vector<Frame>` 保存开放列表或字典、字典待填键和上一个键。完整叶子或容器通过 `EventSink` 提交；`TreeBuilder` 维护自己的构建栈并生成保留重复条目的 `Document`。`finish()` 处理 EOF 截断。一次性 `parse_bytes` 只是创建 `TreeBuilder + StreamParser` 后喂入全部数据。

所有偏移均为相对完整逻辑输入的绝对半开范围。分块边界只改变 `feed` 调用次数，不改变 `fed_offset_`、状态机或输出。

## 构建与验证命令

```bash
bash run_tests.sh
make all
./build/test_bencode
python3 tools/acceptance.py
./build/bencode-bench --rounds=5 --gate-mbps=250 --output=artifacts/benchmark-report.json
```

ASan/UBSan 直接编译命令见 README。

## 当前已验证结果

- C++ 测试：162,232 项断言，0 失败。
- ASan + UBSan：同一测试集通过，无内存或未定义行为报告。
- Python 独立验收：132 个有效样本、552 次分块树/范围对账通过；165 个错误/截断/变异样本、355 次错误码和偏移对账通过。
- 性能（最终 `run_tests.sh` 生成的报告）：混合字典负载 70,749,599 字节，5 轮中位 492.904 MB/s；单二进制串 67,108,873 字节，中位 1178.567 MB/s；门禁均为 250 MB/s。共享负载波动下开发期峰值更高。
- 活跃容器状态：2048 层开放列表为 98,304 字节，低于 131,072 字节上限。

## 关键决策与剩余风险

- 默认保留重复键并在 `duplicate_keys` 中报告；严格规范调用方可开启 `reject_duplicate_keys`。这样同时满足“重复键不能悄悄覆盖”和可能的严格失败契约。
- 默认最大深度 2048，恰好使实测栈状态低于 128 KiB；需要更深输入可显式提高 `max_depth`，此时内存上限会随深度增长。
- 超出 int64 的整数保留精确十进制文本和 `integer_fits_int64=false`，JSON 中 `integer` 为 `null`；没有引入大整数依赖。
- 性能数字受共享机器负载影响，最终以 `run_tests.sh` 生成的 `artifacts/benchmark-report.json` 为准。
