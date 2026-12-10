# mmdbreader

一个无第三方依赖、只读 `mmap` 的 MaxMind DB 读取器。它直接遍历二进制搜索树和数据区，不把整库复制到 Python 堆；损坏指针、环和截断载荷都会带绝对文件偏移报错，不会返回猜测值。

## 能力

- 支持 24/28/32 位搜索树记录、IPv4 数据库、IPv6 数据库和 IPv4-in-IPv6 起始节点。
- 支持全部标准数据区类型：pointer、UTF-8 string、double、bytes、uint16/32/64/128、int32、map、array、boolean、float。
- `lookup_trace()` 返回每一步的位、节点号、记录字段绝对偏移、原始记录值、数据指针和最终数据偏移。
- `try_lookup()` 把结构错误放进 `LookupResult.error`，不抛异常。
- 数据指针指向指针、保留记录值、数据区越界、容器环和截断字段都会报稳定错误偏移。
- 元数据从文件末尾 128 KiB 内最后一个 `\xab\xcd\xefMaxMind.com` 标记解析。
- 同时提供 `maxminddb` 兼容导入名，但请求的 API 以 `mmdbreader` 为准。

## 快速开始

```python
from mmdbreader import Reader

with Reader("GeoLite2-City.mmdb") as reader:
    record, prefix_len = reader.get_with_prefix_len("2.125.160.216")
    print(prefix_len, record)

    trace = reader.lookup_trace("2.125.160.216")
    for step in trace.path:
        print(step.depth, step.bit, step.node, step.record_offset, step.kind)

    result = reader.try_lookup("2001:db8::1")
    if result.error is not None:
        print(result.error.code, result.error.offset)
```

`Reader` 接受路径、`bytes`、`mmap` 或二进制文件对象。路径使用只读 `mmap`；`bytes` 输入不会额外复制。

## 错误偏移契约

所有 `MMDBError.offset` 都是完整数据库文件中的绝对字节偏移。

- 树记录值损坏：指向该记录字段的首字节。
- 数据区 pointer 损坏或越界：指向 pointer 控制字节（某些非法目标会指向目标控制字节）。
- 截断字段：指向第一个缺失字节。
- 环：指向进入活动容器/重复节点的 pointer 或记录字段。
- 完整路径查询出错时，`error.path` 还包含经过的树记录字段偏移。

截断的 map、array、string、bytes、整数、浮点或 pointer 不会产生部分结果。

## 路径与边界语义

`get_with_prefix_len()` 对 IPv4-in-IPv6 查询走元数据推导出的 IPv4 起始节点，返回普通 IPv4 前缀长度。

`lookup_trace()` 默认从根节点走完整 128 位路径，因此 IPv4-in-IPv6 会显示 96 个零位步骤；`from_root=False` 可查看优化后的 IPv4 起始路径。两种路径对应同一个记录和同一边界行为。

缓存只按完整 packed 地址或完整数据偏移命中：

- 热地址缓存保存精确的 `(prefix, data_pointer, data_offset)`；未命中的边界地址仍完整遍历搜索树。
- 记录缓存保存 `marshal` 紧凑模板，命中时重建全新对象，调用方修改返回值不会污染后续查询。
- 记录缓存默认上限为数据区大小的 50%，最多 256 条，不复制整库。
- 缓存外保留的读取器状态只有元数据、少量整数和 IPv4 起始节点。

## CLI

```bash
python -m mmdbreader inspect GeoLite2-City.mmdb --json
python -m mmdbreader lookup GeoLite2-City.mmdb 2.125.160.216 --trace
python -m mmdbreader bench GeoLite2-City.mmdb \
  --addresses 2.125.160.216 81.2.69.142 89.160.20.112 \
  --iterations 20000
```

`bench` 输出 p50/p95/p99、数据区大小、缓存外辅助内存、记录缓存占用。默认门槛为 p99 小于 50 微秒、缓存外辅助内存小于数据区的 20%。极小测试库仅元数据就可能超过 20%，可用 `--skip-memory-gate` 只报告不判定。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试覆盖 24/28/32 位节点、IPv4/IPv6、IPv4-in-IPv6 完整/快速路径、全部标准数据类型、保留指针、树环、数据容器环、数据区越界、截断字符串和缓存边界正确性。

## 设计说明

搜索树按记录宽度直接解码，不创建节点对象数组。数据区解码带 65,536 值、512 深度和 2 MiB 载荷上限，并以活动容器集合检测环。`mmap` 保持只读，解码只分配当前查询的结果与小型缓存。

这不是 MaxMind 官方实现；它是按 MaxMind DB 2.0 格式规范实现的独立读取器。
