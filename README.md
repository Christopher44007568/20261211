# stable-string-dict

`stable-string-dict` 是一个零第三方运行时依赖的 Python 字符串字典组件，用紧凑 C11 内核和 `ctypes` 为大批 token 建立稳定的 `uint32` ID。它面向换行分隔的 GB 级 token 流，同时提供单字符串、Python 可迭代对象、调用方预分配数组和原子持久化接口。

## 核心语义

- 相同 UTF-8 字节始终映射到同一个 ID。`str` 按 UTF-8 编码，`bytes`、`bytearray` 和 `memoryview` 按原始字节处理。
- ID 从 1 开始，等于不可变记录序号加一。记录只追加，不回收 ID，因此历史 ID 在删除、重启和重复编码后仍然可以解码。
- 重复 `add`、重复批量编码或重复扫描同一语料不会创建新记录或新编号。
- 删除是软删除。删除活跃记录时清除 active 标志并将 `version` 加一。删除不存在或已经删除的字符串返回 `False`，版本不变。
- 对已删除字符串再次调用 `add` 或使用 `create=True` 的流编码时，复用原 ID，恢复 active，并将 `version` 再加一。活跃记录的重复加入不增加版本。
- 快照保存全部记录、版本、状态、哈希和连续字符串池。保存使用同目录临时文件、`os.replace` 和目录 fsync。空字典也可以保存和重新加载。
- 同一 ID 可以重复解码，返回原始字节或指定编码的字符串。

版本状态可以通过 `record_info(id)` 查看，字段包括 `identifier`、`text`、`version`、`active` 和 `length`。

## 构建

运行环境需要 Python 3.10+ 和一个 C11 编译器，例如 gcc、clang 或设置 `CC`。

```bash
python3 scripts/build_native.py
```

导入 `stringdict` 时，如果 `stringdict/libstringdict.so` 缺失或比 `native/stringdict.c` 旧，`_native.py` 会自动调用构建脚本。仓库当前环境中也保留了已编译的 x86_64 Linux 共享库。

## 快速开始

```python
from stringdict import StringDictionary

dictionary = StringDictionary(expected_tokens=200_000)

assert dictionary.add("token_0000000") == 1
assert dictionary.add("token_0000001") == 2
assert dictionary.add("token_0000000") == 1
assert dictionary.decode(1) == "token_0000000"

corpus = open("tokens.txt", "rb").read()
ids = dictionary.encode_bytes(corpus)
print(len(ids), ids.as_array()[:10])

dictionary.save("tokens.sdd")
restored = StringDictionary.load("tokens.sdd")
assert restored.decode(1) == "token_0000000"
```

完整可运行示例见 [examples/quickstart.py](/home/hj/userfeedback2/uid5-0047/examples/quickstart.py)。

## 批量接口

对于已经按单字节分隔符切分的大规模文本，使用字节流路径可以避免把数千万 token 全部装箱成 Python 字符串和列表。

```python
from array import array

count = dictionary.count_stream_tokens(corpus, separator=b"\n")
output = array("I", [0]) * count
count, checksum = dictionary.encode_into(
    corpus,
    output,
    separator=b"\n",
    create=True,
    compute_checksum=False,
)
assert count == len(output)
```

`encode_bytes` 返回拥有 C 侧 ID 缓冲的 `IDBuffer`。它支持 `len()`、整数下标、迭代和 `as_array()` 复制为 `array("I")`。需要把结果留在 Python 中时调用 `as_array()`，不需要时调用 `close()` 或使用上下文管理器。

`encode_into` 只接受 `array("I")`（要求 typecode 为 `I` 且元素宽度为 4）或 `c_uint32` 数组。传入 `array("B")` 等宽度不匹配的缓冲区会在进入 C 内核前抛出 `TypeError`。容量不足时抛出 `BufferCapacityError`，其 `required_count` 是该流的完整 token 数。`create=False` 只解析活跃记录，遇到未知或已删除 token 抛出 `UnknownTokenError`。

分隔符必须是一个字节。默认按 LF 切分，并去掉 token 末尾的一个 CR，以兼容 CRLF。默认跳过空段；传入 `keep_empty=True` 时保留空 token。

Python 字符串列表仍可使用：

```python
ids = dictionary.encode_many(["alpha", "beta", "alpha", "gamma"])
assert ids == [1, 2, 1, 3]
```

`encode()` 对单个 `str` 或字节类对象返回 ID，对可迭代对象返回 ID 列表。

## 持久化与版本示例

```python
dictionary = StringDictionary(path="tokens.sdd")
token_id = dictionary.add("deprecated-token")

assert dictionary.delete("deprecated-token") is True
info = dictionary.record_info(token_id)
assert info.active is False
assert info.version == 2
assert dictionary.decode(token_id) == "deprecated-token"

assert dictionary.add("deprecated-token") == token_id
assert dictionary.record_info(token_id).version == 3
dictionary.save()

restored = StringDictionary.load("tokens.sdd")
assert restored.record_info(token_id).version == 3
assert restored.decode(token_id) == "deprecated-token"
```

## 验证

一键运行原生构建、16 项单元回归和完整验收：

```bash
./run_all_tests.sh
```

只运行单元测试：

```bash
python3 -m unittest discover -s tests -v
```

运行性能与正确性验收，报告写入 `artifacts/acceptance-report.json` 和 `artifacts/benchmark-report.json`：

```bash
python3 acceptance.py --profile full
```

可选规模为 `quick`（64 MiB）、`standard`（256 MiB）和 `full`（1024 MiB）。也可以单独运行基准：

```bash
python3 benchmarks/benchmark.py --profile full --output artifacts/benchmark-report.json
```

验收负载使用 200,000 个确定性 token `token_0000000` 到 `token_0199999`，每个逻辑 token 为 13 字节并加 LF 组成 14 字节行。1024 MiB 精确截断后包含 76,695,845 个 token，其中尾部 8 字节形成第 200,001 条记录。

吞吐主门禁是 3 轮全新字典首次建典冷编码速率的中位数。每轮使用新的 `StringDictionary` 和精确长度的 `array("I")` 输出，计时包含字典构造与 `encode_into(create=True)`；token 计数和输出数组分配在计时区外。这个口径直接覆盖“从空工程为大批 token 首次建立映射”，不用已建立词典上的重复查询替代首次建典。内存门禁使用 `memory_stats()["allocated_bytes"]`，即 C 侧哈希表、记录数组、字符串池容量和字典结构的分配总量，除以原始语料字节数，阈值为 40%。报告同时记录热重复编码、仅查询路径、RSS、抽样往返、边界 ID 和逐轮速率。

2026-12-11 07:22（Asia/Shanghai）在 AMD Ryzen 7 9700X、Python 3.12.3、Ubuntu 24.04 WSL2 和共享主机仍有其他任务的条件下，`./run_all_tests.sh` 端到端通过。1 GiB 负载的三轮冷建典速率为 1.073、1.354、1.337 GB/s，中位数 1.337 GB/s；七轮热重复编码中位数 1.346 GB/s，三轮 `create=False` 查询中位数 1.410 GB/s。字典原生分配为 10,485,808 字节，占 1,073,741,824 字节原文的 0.9766%。完整机器信息、逐轮秒数和校验结果见 [artifacts/acceptance-report.json](/home/hj/userfeedback2/uid5-0047/artifacts/acceptance-report.json) 与 [artifacts/benchmark-report.json](/home/hj/userfeedback2/uid5-0047/artifacts/benchmark-report.json)。共享主机上的并行任务会影响单轮绝对值，因此验收使用中位数并保留每轮数据。

## 工程结构

- `stringdict/native/stringdict.c`：C11 内核，包含 CRC32C 运行时分发与软件回退、开放寻址哈希、紧凑记录、连续字符串池、分段扫描、原子快照和内存统计。
- `stringdict/_native.py`：`ctypes` ABI、共享库自动构建、`StdStats` 和 `IDBuffer` 生命周期。
- `stringdict/core.py`：线程锁、Python 类型转换、版本规则、错误类型、缓冲校验、持久化和统计 API。
- `tests/test_stringdict.py`：基础映射、Unicode、空串、版本、重启、空快照、流边界、缓冲宽度、容量错误、随机差分和并发测试。
- `benchmarks/benchmark.py`：确定性语料、冷建典、重复编码、抽样往返、内存比例和 JSON 报告。
- `acceptance.py`：单元测试子进程和性能门禁的统一入口。

哈希表只用于快速定位候选记录，最终始终比较长度和原始字节，因此哈希碰撞不会产生错误映射。

Repository initialized for 20261211.
