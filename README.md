# Parquet 流式页头扫描器

本项目从空目录实现了一个无第三方依赖的 Go 扫描器，用于顺序读取 Parquet
列式文件中的 Thrift Compact `PageHeader`，并结合尾部 `FileMetaData`
确定每个列块的压缩方式、数据版本、编码、统计字段和正文边界。

扫描器只解析页头与元数据并精确定位正文，不解压或解码页内数据。

## 能力边界

- 解码 `PageHeader` 的页类型、未压缩/压缩正文大小、CRC、V1/V2 数据页头、
  字典页头和 `Statistics` 字段。
- 从 `FileMetaData` 读取列路径、`CompressionCodec`、`data_page_offset`、
  `dictionary_page_offset`、`total_compressed_size` 和 `OffsetIndex`。
- 按列块独立顺序扫描，校验页起始偏移、正文偏移、正文长度、页间连续性、
  列块总字节数、页脚偏移和 `OffsetIndex` 总页长。
- 任意读取分块边界不改变结果。测试覆盖 1、2、3、7、16、64、4096 字节分块。
- 统计字段损坏或语义异常时记录 `statistics.valid=false`，不影响顶层
  `compressed_page_size` 和正文定位。
- 未知页类型或编码码值原样保留并告警，不会跳过对应页或改变后续偏移。
- 使用固定 32 KiB 流式读缓冲，不把整个文件或页正文载入内存。JSON 默认报告
  会收集页记录；需要事件式低驻留输出时使用 `--format jsonl`。

## 目录

- `internal/compact/`：Thrift Compact 游标、varint、字段跳过和编码工具。
- `internal/parquet/header.go`：Parquet `PageHeader` 与统计字段容错解码。
- `internal/parquet/scan.go`：任意 `io.Reader` 上的顺序页扫描和分块读取器。
- `internal/parquet/footer.go`：尾部 `FileMetaData` 与 `OffsetIndex` 解码。
- `internal/parquet/file.go`：文件级列块扫描、偏移交叉校验和报告。
- `internal/parquet/fixture.go`：确定性 Parquet 布局测试夹具生成器。
- `cmd/pagescan/`：命令行扫描、JSONL 事件输出和性能基准。
- `cmd/mkparquet/`：生成富字段测试夹具与偏移清单。
- `testdata/real/`：用独立临时模块中的 `parquet-go` 生成的真实 V1/V2、
  Snappy/Zstd/Gzip/Uncompressed 样本；本模块自身不依赖第三方 Go 包。
- `acceptance.py`：纯 Python 标准库端到端验收。
- `run_all_tests.sh`：格式检查、`go vet`、Go 测试和端到端验收入口。

## 快速验证

```bash
./run_all_tests.sh
```

也可以分步运行：

```bash
gofmt -l cmd internal
go vet ./...
go test -count=1 ./...
python3 acceptance.py
```

验收报告会写入 `artifacts/acceptance-report.json`，包含偏移一致性、
统计损坏、错误页脚偏移、截断页头、JSONL 事件和 400 MiB/s 性能门限。

## 命令行

构建并扫描完整 Parquet 文件：

```bash
go build -o artifacts/bin/pagescan ./cmd/pagescan
./artifacts/bin/pagescan scan path/to/file.parquet
```

输出逐页 JSON 事件和最终 summary：

```bash
./artifacts/bin/pagescan scan --format jsonl path/to/file.parquet
```

生成固定规模的流式基准文件并测量扫描吞吐：

```bash
./artifacts/bin/pagescan bench --bytes-mb 256 --page-kb 64 --gate-mib-s 400
```

## 库用法

```go
report, err := parquet.ScanFile("example.parquet", parquet.FileOptions{
    BufferSize: 32 * 1024,
})
if err != nil {
    log.Fatal(err)
}
for _, page := range report.Pages {
    fmt.Printf("%s at %d, body=%d+%d, codec=%s, encoding=%s\n",
        page.Type, page.StreamOffset, page.HeaderLength, page.BodySize,
        page.Codec, page.Encoding)
}
```

面向任意到达分块的底层入口是 `parquet.ScanReader`。调用方可以把任意
`io.Reader` 包成 `parquet.NewChunkReader(reader, chunkSize)`；解析器只依赖
连续字节流，不要求一次收到完整页头。

## 验证过的关键故障场景

- 富夹具包含字典页、V1 DataPage、V2 DataPage、RLE_DICTIONARY、
  DELTA_BINARY_PACKED、ZSTD 和未知编码 99。
- 真实 `parquet-go` 文件最多包含 500 页，所有页的顺序偏移、列块字节数和
  `OffsetIndex` 总页长均校验一致。
- 将统计中的 varint/边界字节改写后，扫描器仍得到相同页起始、正文偏移和
  结束偏移。
- 将页脚中的 `data_page_offset` 改成同长度错误值后，页数仍为 4，但验收以
  非零状态和 `data page offset` 错误失败。
- 在第二页头中间截断时，已完成的第一页偏移和结束位置保持不变，截断错误
  不会被当成下一合法页。
