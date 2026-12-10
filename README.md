# JWT / JWS Compact Decomposer

`jwt_decomposer` 是一个零第三方依赖的 Python 新组件，负责把 JWT 或 JWS 的紧凑序列化串严格拆成 `header.payload.signature` 三段，并完成 Base64URL 解码、JSON 对象解析、重复声明保留、边界与错误偏移校验。组件不做签名验证，也不会把缺段补成空值。

## 交付内容

- `jwt_decomposer/parser.py`：三段边界扫描、单令牌拆解、增量累加器和多令牌流解析。
- `jwt_decomposer/codec.py`：严格 Base64URL 与异常填充校验，错误坐标映射回原始输入。
- `jwt_decomposer/json_codec.py`：嵌套 JSON 解析，保留重复成员的原始顺序和全部值。
- `jwt_decomposer/benchmark.py`：5 万 token/s 吞吐与单令牌内存探针。
- `jwt_decomposer/cli.py`：`parse`、`stream`、`benchmark` 命令行入口。
- `tests/test_decomposer.py`：10 组 unittest，覆盖任意分块等价、缺段、多段、填充、重复声明和流隔离。
- `acceptance.py`：运行测试和性能门禁，写入 `artifacts/acceptance-report.json`。
- `run_checks.sh`：一键编译、验收和基准。

## 快速使用

```python
from jwt_decomposer import decompose

token = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.signature-bytes"
result = decompose(token)

result.header["alg"]                # HS256
result.payload["sub"]               # user1
result.signature                    # 原始签名段字符串
result.signature_bytes              # Base64URL 解码后的签名字节
result.header_span.start            # 头段在原串中的字节起始偏移
result.payload_span.end            # 载荷段结束偏移
result.signature_span               # 签名段半开区间
result.dot_offsets                  # 两个点号的绝对偏移
```

如果 JSON 中存在重复声明，普通映射访问保留最后一个值，同时 `pairs` 和 `get_all()` 保留全部声明：

```python
result.payload.duplicate_keys       # ("sub",)
result.payload.get_all("sub")       # ["first", "second"]
```

## 任意分块与连续令牌

单令牌可以按任意字节块喂入，在 `finish()` 时使用与完整读取相同的核心解析逻辑：

```python
from jwt_decomposer import IncrementalDecomposer

parser = IncrementalDecomposer()
for chunk in chunks:
    parser.feed(chunk)
result = parser.finish()
```

对于空白分隔的连续令牌流，`StreamJwtDecomposer` 按空白边界切出每个令牌并独立解析。某个令牌的异常填充、缺段或签名边界错误只会生成该令牌的失败结果，不会改变下一个令牌的切片起点：

```python
from jwt_decomposer import parse_stream

outcomes = parse_stream(chunk_iterable)
for outcome in outcomes:
    if outcome.ok:
        print(outcome.start, outcome.end, outcome.decomposition.payload)
    else:
        print(outcome.index, outcome.error.code, outcome.error.offset)
```

## 边界契约

紧凑串必须恰好有两个点号并形成三个段：

- 没有点号或只有一个点号时，抛出 `missing_segments` 或 `missing_signature_segment`，不补空段。
- 出现第三个点号时，抛出 `too_many_segments`，主错误偏移指向第一个额外点号。因此载荷 JSON 即使内容正确，签名段边界错误仍会失败。
- Base64URL 字符集为 `A-Za-z0-9-_`。无填充 JWT 编码和合法的 `=` 填充都可接受。
- 填充位置错误、填充数量错误、长度模 4 为 1 或包含非法字符时，抛出对应的 `*_invalid_padding*`、`*_invalid_base64url_character` 等错误，并给出原始输入偏移。
- 头和载荷必须是 JSON 对象。嵌套对象、数组、`null`、布尔值和 Unicode 字符串由标准库 JSON 解析器处理。
- 默认允许 `header.payload.` 这种空签名段，以支持 `alg: "none"` 的无签名 JWS 形态；传入 `allow_empty_signature=False` 可改为拒绝。
- 偏移按 UTF-8 字节坐标计算。合法 JWT/JWS 紧凑串全部为 ASCII，因此有效令牌的字节偏移与字符偏移相同。JSON 内部错误另带 `decoded_offset`，并提供映射到编码段的 `segment_offset`。

主要错误对象包含 `code`、`message`、`offset`、`segment`、`segment_offset`、`decoded_offset`、`expected` 和 `actual`，也可以调用 `to_dict()` 输出。

## 验证

```sh
python3 -m unittest discover -s tests -v
python3 acceptance.py
./run_checks.sh
python3 -m jwt_decomposer.benchmark --count 50000
```

命令行示例：

```sh
python3 -m jwt_decomposer parse "$TOKEN"
printf '%s\n' "$TOKEN" | python3 -m jwt_decomposer stream
```

在当前 Ubuntu 24.04、Python 3.12 环境中，471 字节代表性令牌的 50,000 次解析复测约为 86,000 tokens/s；多个代理并发占用 CPU 时，一键检查中的基准仍高于 58,000 tokens/s。单令牌解析的 `tracemalloc` 峰值约 6–9 KiB，低于 64 KiB。最近一次机器生成的数字见 `artifacts/benchmark-report.json` 和 `artifacts/acceptance-report.json`，也可以用上面的命令重新测量。

## 非目标

本组件是拆解器，不校验签名、不验证 `exp`/`iss`/`aud` 等声明，也不处理 JWE 的五段加密序列化。它保证格式边界、编码、JSON 结构和错误坐标，密码学验证应由使用方在得到 `signature_bytes` 和签名输入 `header_segment.payload_segment` 后完成。
