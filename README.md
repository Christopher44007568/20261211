# QPACK 解码器（UID 5-0029）

零第三方依赖的 C11 QPACK（RFC 9204）解码器，附带 Python ctypes 绑定、C 单元测试、Python 契约测试和原生吞吐/内存门禁。实现面向 QUIC/HTTP3 解码器场景，重点保证整块字段集合一致、流状态隔离、阻塞恢复、取消即时释放和有界资源。

## 硬要求对应

| 题目要求 | 实现方式 | 验证 |
| --- | --- | --- |
| 动态表插入、重复项 | 实现 Set Dynamic Table Capacity、Insert With Name Reference、Insert With Literal Name、Duplicate；按 RFC 32 字节/条目的大小记账和 FIFO 驱逐，重复项保留独立绝对索引 | RFC Appendix B.2-B.5 向量、C 测试、2000+ 随机差分场景 |
| 阻塞尚未到达的动态表项 | 先重建 Required Insert Count，`RIC > insert_count` 时返回 `QPACK_BLOCKED` 并保留完整块；编码器更新后调用 resume，不在中途发布字段 | 阻塞恢复测试和随机乱序调度 |
| 不无限等待、不提交部分头 | `feed_header` 是非阻塞状态机调用。阻塞块受 `max_blocked_streams` 和 `max_block_bytes` 限制；只有整块解析和 RIC/引用一致性通过后才返回 `QpackFieldSet` | 错误路径测试、ASan/UBSan |
| 流绑定和乱序隔离 | 每个 `QpackConn` 拥有独立动态表、挂起块表和解码器输出队列；流 ID 只用于 ACK/Cancel 指令。不同连接对象不共享可变状态 | 双连接隔离测试、同连接多流测试 |
| 流取消立即释放且不污染后续连接 | `qpack_conn_cancel_stream` 删除该流的挂起块并生成 `Stream Cancellation`（`01` + 6 位流 ID）；新连接从空表开始 | C/Python 取消测试、ASan leak check |
| 错误原因与整块参考一致 | 稳定返回 HTTP/3 QPACK 错误码 `0x0200`/`0x0201` 和细粒度 `QpackReason`，覆盖截断、整数溢出、Huffman、静态/动态索引、驱逐、RIC 回绕/不匹配、负 Base、容量超限、空字段名等 | 负向测试和变异差分 |
| 吞吐 ≥ 200 MB/s | 热路径使用紧凑游标、静态表只读数据、Huffman trie 和复用的分块暂存 arena | `make bench` 门禁，当前容器实测约 0.9-1.1 GB/s |
| 单连接资源 < 24 KB | `qpack_conn_memory_peak_bytes` 统计连接对象、表元数据、动态字符串、挂起块和暂存 arena；基准工作负载峰值 7344 字节 | `artifacts/acceptance-report.json` |

## 一键验证

```bash
./run_tests.sh
```

该脚本执行 `acceptance.py`，后者运行：

1. `make test`，编译共享库和 C 测试，运行 111 项 C 检查以及 8 个 Python unittest（含 100 流取消和内存预算压力）。
2. 运行 256 MiB 原生基准并使用 `--gates` 检查 200 MB/s 和 24 KiB。
3. 写入 [artifacts/acceptance-report.json](artifacts/acceptance-report.json) 和 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)。

也可以分步运行：

```bash
make test
make bench
./build/qpack-tests
PYTHONPATH=python python3 -m unittest discover -s tests -p 'test_qpack_contract.py' -v
```

ASan/UBSan 检查：

```bash
# 手动编译到 build/asan-final 后链接 tests/test_qpack.c
LD_LIBRARY_PATH=/home/hj/.local/lz4-gcc-root/usr/lib/x86_64-linux-gnu \
ASAN_OPTIONS=detect_leaks=1 ./build/qpack-tests-asan-final
```

当前仓库中的 ASan 二进制已用最新源码编译并通过 111 项检查。

## C API

公共头文件是 [include/qpack/qpack.h](include/qpack/qpack.h)，构建产物是 `build/libqpack.so`。

```c
#include "qpack/qpack.h"

QpackConfig config;
qpack_config_default(&config);
config.max_table_capacity = 4096;
config.max_blocked_streams = 16;

QpackConn *conn = qpack_conn_new(&config);

/* 编码器流可以按任意字节段喂入；不完整尾指令会在内部保留。 */
qpack_conn_feed_encoder(conn, encoder_bytes, encoder_len);

QpackFieldSet fields;
QpackStatus status = qpack_conn_feed_header(
    conn, stream_id, header_block, block_len, &fields);

if (status == QPACK_BLOCKED) {
    qpack_conn_feed_encoder(conn, more_encoder_bytes, more_len);
    status = qpack_conn_resume_header(conn, stream_id, &fields);
}

if (status == QPACK_OK) {
    for (size_t i = 0; i < fields.count; ++i) {
        const QpackField *field = &fields.fields[i];
        printf("%.*s: %.*s\n",
               (int)field->name_len, field->name,
               (int)field->value_len, field->value);
    }
}

uint8_t control[256];
size_t control_len = 0;
qpack_conn_take_decoder(conn, control, sizeof(control), &control_len);

/* 流重置或放弃读取时立即释放挂起块并排队取消指令。 */
qpack_conn_cancel_stream(conn, stream_id);

printf("peak library state: %zu bytes\n",
       qpack_conn_memory_peak_bytes(conn));
qpack_conn_free(conn);
```

`QpackFieldSet` 中的指针由连接内暂存 arena 持有，在同一连接下一次解码前有效。需要长期保留时应立即复制。

## Python API

[python/qpack_decoder](python/qpack_decoder) 是 `libqpack.so` 的 ctypes 绑定，不需要第三方 Python 包。

```python
import sys
sys.path.insert(0, "python")

from qpack_decoder import Decoder, StreamBlocked

with Decoder(max_table_capacity=4096, blocked_streams=16) as decoder:
    decoder.feed_encoder(encoder_stream_bytes)
    control, headers = decoder.feed_header(4, header_block_bytes)
    print(control.hex(), headers)

    try:
        decoder.feed_header(8, delayed_block)
    except StreamBlocked:
        decoder.feed_encoder(missing_table_updates)
        control, headers = decoder.resume_header(8)

    print(decoder.cancel_stream(9).hex())
    print(decoder.memory_peak_bytes)
```

## 线格式覆盖

- Required Insert Count 的 8 位前缀整数和 RFC 9204 模 `2 * MaxEntries` 回绕重建。
- Sign + 7 位 Delta Base，以及正/负 Base 公式。
- Indexed Field Line（静态/动态相对 Base）。
- Indexed Field Line with Post-Base Index。
- Literal Field Line with Name Reference（静态/动态、4 位前缀、N 位）。
- Literal Field Line with Post-Base Name Reference（3 位前缀、N 位）。
- Literal Field Line with Literal Name（3 位名称长度前缀、N/H 位）。
- 标准 7 位前缀字符串和 QPACK 内嵌前缀字符串。
- RFC 7541 HPACK 静态 Huffman 表、EOS 拒绝和填充位校验。
- 99 项 QPACK 静态表。
- Section Acknowledgment 与 Stream Cancellation 编码。

## 目录结构

```text
include/qpack/qpack.h          公共 C ABI 和稳定错误码
src/qpack.c                    连接生命周期、内存账本、控制队列、公共入口
src/qpack_internal.h           内部结构和解析接口
src/qpack_tables_data.c        RFC 9204 静态表和 RFC 7541 Huffman trie
src/huffman.c                  Huffman 解码和填充校验
src/wire.c                     游标、前缀整数、字符串读取
src/dynamic.c                  动态表、容量调整、插入、驱逐和绝对索引
src/encoder_stream.c           编码器流指令和跨分片尾部缓冲
src/decoder.c                  字段块前缀、表示解析、RIC 一致性和暂存
src/session.c                  挂起块、恢复、取消和流生命周期
src/bench.c                    吞吐和内存门禁基准
python/qpack_decoder/          ctypes 绑定和事件式 Python API
tests/test_qpack.c             C11 单元/向量/生命周期测试
tests/test_qpack_contract.py   Python ctypes 契约测试
acceptance.py                  构建、测试、基准和 JSON 报告
run_tests.sh                   一键入口
artifacts/                     测试日志和验收/基准报告
```

## 验证说明

开发期间使用 RFC 原文向量、2000 组以上随机合法 QPACK 场景、500 组全 Huffman 场景、320 次插入的 RIC 回绕场景，以及约 1 万组字节变异，与本机临时安装的 ls-qpack Python 绑定进行了差分比较。合法场景的字段集合和 ACK/Cancel 控制字节一致。变异测试中发现的空字段名等过宽接受问题已在本实现中收紧。

性能数字来自当前共享容器中的固定 90 字节、7 字段工作负载，循环解码 2,982,617 次共 268,435,530 字节。机器负载和调用方封装会影响绝对值，但门禁阈值有较大余量。内存数字是库自身的连接状态账本，不包含进程的 C 运行时 RSS、malloc 元数据和只读静态表。
