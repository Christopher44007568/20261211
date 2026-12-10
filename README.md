# dwarfline

零第三方依赖的 Go DWARF `.debug_line` 行号映射读取器。它把原始行程序解析成稳定的地址表，支持任意 `io.Reader` 分块输入、截断前缀、连续多个编译单元，以及 ELF 文件中的 `.debug_line` 段。

## 硬要求对照

| 题目要求 | 实现与验证 |
| --- | --- |
| 特殊与标准行操作 | 实现 special opcode 公式、`DW_LNS_copy`、`advance_pc/line`、`set_file/column`、`negate_stmt`、`set_basic_block`、`const_add_pc`、`fixed_advance_pc`、`prologue_end`、`epilogue_begin`、`set_isa`，以及扩展操作 `end_sequence`、`set_address`、`define_file`、`set_discriminator`。 |
| 目录切换和文件表引用 | 支持 DWARF 2–4 的 NUL 字符串目录/文件表、目录索引和文件编号，支持 DWARF 5 的 `LNCT`/`form` 描述表、`DW_FORM_string`、`DW_FORM_strp`、`DW_FORM_line_strp`、`data1/2/4/8`、`udata`、`sdata`、`block` 和 `data16`。 |
| 序列终止和状态隔离 | `DW_LNE_end_sequence` 输出终止行并把状态机寄存器重置为头部默认值。每个 unit 使用独立头部、文件表和状态；连续输入中的多个编译单元不会共享 `FileIndex`、行号、地址或标志。 |
| 数据截断和任意切开 | 核心状态机只依赖绝对偏移游标。`ParseBytes` 与 `ParseReader` 使用同一套解析逻辑。测试对富夹具的每个前缀以及 1、2、3、5、7、11、16、32、64、128、257、4096 字节切分和随机切分比较完整 `Signature`，错误码与错误偏移也一致。 |
| 首个坏位置 | `ParseError.Offset` 是完整输入中的零基绝对字节偏移。结构错误后停止当前流，`Report.Records` 仍保留错误前已发出的行。 |
| 记录、文件编号和错误位置稳定 | `Report.Signature()` 包含每条记录的 unit、sequence、kind、offset、address、line、column、file index、file、path 和 end 标记，也包含首个错误。分块测试使用 `reflect.DeepEqual` 比较该签名。 |
| 读取带宽至少 80 MB/s | 确定性负载为 8,000,062 字节、1,000,001 条记录。最终 `./run_tests.sh` 的 9 轮报告 `artifacts/dwarfline-benchmark.json` 中位吞吐为 93.28 MiB/s（约 97.8 MB/s），最佳 96.57 MiB/s。脚本以 9 轮最佳单遍作为抗调度抖动的硬门禁，本次中位数也超过 80。另有 11 轮报告 `artifacts/dwarfline-benchmark-median.json`，中位 92.22 MiB/s、最佳 96.25 MiB/s。 |
| 辅助占用低于输出表 1.2 倍 | 同一报告中紧凑行表约 96,000,096 字节，GC 后 `HeapAlloc-RecordTableBytes` 约 356 KB，`auxiliary_ratio=0.0037`，远低于 1.2。解析热路径使用无指针的紧凑 `Record` 和固定大小行块。 |
| 真实 DWARF 交叉核对 | 用本机 GCC 13 生成 DWARF 4/5 夹具，并与 Go 1.27 `debug/dwarf` 交叉核对 Go 标准库自带的 GCC/Clang DWARF 3/4/5 和 zstd 压缩夹具。7 个真实 ELF 共 98 条记录的地址、行、列、文件编号和终止记录全部一致，日志见 `artifacts/stdlib-crosscheck.log`。 |

## 一键验证

```bash
./run_tests.sh
```

脚本依次执行 `gofmt` 检查、`go vet`、全部单元和等价性测试、构建三个命令、生成两个连续编译单元的冒烟文件、校验 40,002 条记录和第二个 CU 的起始地址，最后运行吞吐与内存门禁并写入 `artifacts/dwarfline-benchmark.json`。

也可以分步运行：

```bash
go test -count=1 ./...
go test -run 'TestChunkedReadersMatchWholeFile|TestTruncatedPrefixesAreChunkIndependent' -count=1 -v .
go build -o bin/dwarfline ./cmd/dwarfline
go build -o bin/dwarflinebench ./cmd/dwarflinebench
go build -o bin/dwarfgen ./cmd/dwarfgen
```

## CLI

解析原始 `.debug_line` 字节流或 ELF 文件，默认输出带来源文件展开字段的 JSON：

```bash
./bin/dwarfline /path/to/object.o
./bin/dwarfline --format=text /path/to/sample
cat generated.line | ./bin/dwarfline --format=json -
```

JSON 中每条记录包含紧凑数值字段和可读来源字段：

```json
{
  "unit": 0,
  "sequence": 0,
  "offset": 124,
  "address": 4425,
  "line": 2,
  "column": 19,
  "file_index": 1,
  "is_statement": true,
  "end_sequence": false,
  "kind": "row",
  "file": "sample.c",
  "directory_index": 1,
  "path": "/tmp/dwarf-probe/sample.c"
}
```

解析遇到第一个结构错误时，JSON 仍输出错误前的记录，并在 `error` 中给出稳定错误码和绝对偏移。CLI 向 stderr 打印错误并以退出码 2 结束；文件无法打开等调用错误以退出码 1 结束。

生成确定性多操作负载：

```bash
./bin/dwarfgen --units 2 --records 20000 --out artifacts/generated.line
./bin/dwarfline --format=text artifacts/generated.line | head
```

运行性能和内存门禁：

```bash
./bin/dwarflinebench --units 1 --records 1000000 --runs 9 \
  --out artifacts/dwarfline-benchmark.json
```

也可以直接测量已有原始流或 ELF：

```bash
./bin/dwarflinebench --path /path/to/.debug_line --runs 5
```

## Go API

模块名是 `dwarfline`，只使用 Go 标准库。

```go
import dwarfline "dwarfline"

data, err := os.ReadFile("debug_line.bin")
if err != nil {
    return err
}

report := dwarfline.ParseBytes(data)
if report.Error != nil {
    fmt.Printf("first bad offset=%d code=%s: %s\n",
        report.Error.Offset, report.Error.Code, report.Error.Message)
}

for _, row := range report.Records {
    fmt.Printf("cu=%d seq=%d addr=%#x line=%d col=%d file=%d %s\n",
        row.Unit, row.Sequence, row.Address, row.Line, row.Column,
        row.FileIndex, report.SourcePath(row))
}
```

任意分块读取使用同一个入口：

```go
report, err := dwarfline.ParseReader(chunkedReader)
if err != nil {
    // err is the same *ParseError as report.Error for parse failures.
}
```

需要 DWARF 5 字符串表或端序选项时使用：

```go
report := dwarfline.ParseBytesWithOptions(data, dwarfline.Options{
    ByteOrder:      binary.LittleEndian,
    DebugStr:       debugStrSection,
    DebugLineStr:   debugLineStrSection,
})
```

ELF 文件可直接使用：

```go
report, err := dwarfline.ParseFile("/path/to/binary")
```

`ParseFile` 自动识别 ELF magic，读取精确的 `.debug_line` 段，并把 `.debug_str`、`.debug_line_str` 和每个编译单元的 `DW_AT_comp_dir` 关联到对应 line unit。非 ELF 输入按原始连续 DWARF line stream 处理。

## 输入模型和偏移约定

原始输入是一个或多个连续的 DWARF line-number unit。每个 unit 以 32 位或 DWARF 64 位初始长度开始，随后是版本、头部长度、标准 opcode 长度表、目录表、文件表和行程序。

`ParseError.Offset` 始终相对于调用方传入的完整逻辑输入。对于分块 `io.Reader`，解析器内部缓冲不会改变该坐标。错误码包括：

- `truncated_input`
- `invalid_unit_length`
- `unsupported_dwarf_version`
- `invalid_header_length`
- `invalid_header_value`
- `invalid_opcode_length`
- `invalid_leb128`
- `invalid_extended_opcode`
- `invalid_address_size`
- `invalid_file_index`
- `invalid_directory_index`
- `missing_string_table`
- `unsupported_line_string_form`

默认开启严格文件和目录引用检查。若输入来自已知宽松工具链并希望保留越界编号，可以设置 `Options.AllowUnresolvedReferences`。

## 代码结构

```text
errors.go             稳定错误码和绝对偏移 ParseError
cursor.go             字节切片 / io.Reader 统一游标、LEB128 和精确读取
model.go              Report、Unit、File、Record、签名和来源解析
header.go             DWARF 2-5 头部、目录/文件表、LNCT/form 解码
program.go            行程序状态机和全部标准/扩展操作
state.go              寄存器、special opcode 推进和行快照
row_buffer.go         紧凑行块收集，避免逐行扩容拷贝
json.go               为 CLI JSON 展开 kind、file、directory 和 path
elf.go                ELF 自动识别、.debug_line/字符串段和 comp_dir 关联
workload.go           确定性性能/冒烟负载生成器
cmd/dwarfline         JSON/text CLI
cmd/dwarflinebench    吞吐、RSS、堆和输出表比例门禁
cmd/dwarfgen          生成多 CU 测试流
*_test.go             富编码、分块等价、截断前缀、错误偏移、DWARF5 和性能基准
run_tests.sh          一键验证入口
```

## 验证环境

开发和验证环境为 Ubuntu 24.04、Go 1.27.5、GCC 13.3、Binutils 2.42。`go.mod` 声明 Go 1.23，实现没有第三方依赖。性能数据来自当前共享容器中的单次 `run_tests.sh` 门禁，机器负载变化会使数值波动；正确性等价测试和真实 DWARF 交叉核对不依赖性能阈值。
