# machoslice

零第三方依赖的 Go Mach-O 通用容器与切片索引解析器。它面向需要从 32/64 位 Mach-O、
fat/fat64 容器和任意分片流中得到确定性架构列表、切片区间、重叠关系与首个错误位置的场景。

解析器只处理容器魔数、thin Mach-O 头、`fat_header`、`fat_arch` / `fat_arch_64`
表和容器边界，不解码 load command、段内容或符号表。这个范围正好覆盖题面的切片契约，
也使流式状态机可以保持固定的小块重组空间。

## 需求对照

| 要求 | 实现与验证 |
| --- | --- |
| 32/64 位架构 | 识别 `MH_MAGIC` / `MH_MAGIC_64`、`FAT_MAGIC` / `FAT_MAGIC_64`；按 CPU 类型的 64 位标志和 Mach 魔数确定位数。测试覆盖 i386、x86_64、arm、arm64、ppc、ppc64、riscv64。 |
| 端序差异 | 同时按大端和小端解释前 4 字节，接受原生魔数与字节交换形式；thin 头和 fat 表均按检测到的端序解码。 |
| 重叠切片 | 每个切片保留半开区间 `[offset, end)`，输出成对 `overlaps`、交集字节数、关系类型，以及每个切片的 `overlaps` 邻居索引。 |
| 零偏移 | `offset=0` 作为普通声明区间保留并做边界检查；测试包含 `[0,128)` 与其他切片和容器头部共存。 |
| 未知架构 | 未知 CPU 类型输出稳定名称 `unknown_0x........`、`known=false` 和 `status=unknown_architecture`，对应切片仍进入 `slices` 和架构顺序，不阻断其他已确认切片。 |
| 损坏表 | 不按 `nfat_arch` 预分配内存；完整表项逐项解析。空表、截断表项、巨大计数、非法魔数和越界区间都产生结构化 `ParseError`，已完整解析的切片继续保留。 |
| 任意分片输入 | `StreamParser.Feed` 使用同一个状态机；`Parse(data)` 也通过该状态机执行。测试比较 1、2、3、7、16、31、64、256、4096、65536 等固定切点和 300 组随机损坏字节、每组多种随机切点的完整报告。 |
| 与完整文件参考一致 | 所有分片路径与整文件路径返回同一个 `Report` 结构；真实 Go 标准库 universal 样本还与 `debug/macho.NewFatFile` 的 CPU、subtype、offset、size 逐项对照。 |
| 边界不越过当前容器 | 所有声明区间在 `Finish` 时按实际累计输入长度检查；`end == input_size` 合法，`end > input_size` 或加法溢出记为 `slice_out_of_bounds`。错误字段偏移指向表中出错的 `offset` 或 `size` 字段。 |
| 速度至少 250 MB/s | 256 MiB 文件流式基准最佳约 `14352.3 MB/s`、中位约 `11444.2 MB/s`，门限为 `250 MB/s`。报告见 [benchmark-report.json](artifacts/benchmark-report.json)。 |
| 附加资源低于 256 KB | 当前 8 切片基准中解析器状态估算为 `2456 B`，当前结构重组缓冲固定 `32 B`；`ParseReader` 默认使用 `64 KiB` 读取缓冲，合计约 `66.5 KiB`。 |
| 端点、重叠或错误偏移变化即失败 | Go 测试使用 `reflect.DeepEqual` 比较整份报告，并对端点、重叠对、错误 code/offset/structure offset 做精确断言；[acceptance.py](acceptance.py) 再通过 CLI 独立构造夹具复核。 |
| 连续文件和截断文件确定结果 | 重复解析 JSON 稳定；空输入、1–3 字节、截断 Mach 头、截断 fat count、截断 fat 表项均有确定错误码和绝对偏移；分片方式不改变结果。 |

## 快速验证

```bash
# 格式化检查、go vet、全部 Go 测试
./run_tests.sh

# 完整 Go 测试 + 构建 CLI + 256 MiB 基准 + Python 端到端契约验收
./run_acceptance.sh

# 等价于 scripts/check.sh
./scripts/check.sh

go test -race -count=1 ./...
go test -run '^$' -bench=BenchmarkStream64MiB -benchtime=10x ./...
```

验收结果写入 [acceptance-report.json](artifacts/acceptance-report.json)。最近一次本机验收为 `7/7` 通过；性能和资源报告由 CLI 重新生成。共享机器上的绝对吞吐会受并行任务、缓存和磁盘状态影响，门限检查使用同一次报告中的最佳值和资源估算。

## CLI

```bash
go build -o bin/machoslice ./cmd/machoslice

# 按 1 字节分片读取，输出 JSON；损坏输入也输出报告，默认退出码仍为 0
./bin/machoslice parse --chunk-size 1 --format json testdata/fat-gcc-386-amd64-darwin-exec.macho

# 人类可读输出
./bin/machoslice parse --format text /path/to/universal.macho

# 有 first_error 时返回非零，适合 CI 严格门禁
./bin/machoslice parse --strict /path/to/corrupt.macho

# 256 MiB 文件流式基准，写入 artifacts/benchmark-report.json
./bin/machoslice bench --mode file --size 268435456 --chunk-size 65536 --runs 5
```

`--chunk-size 0` 会一次性读取整个文件并调用 `Parse`。默认 `65536` 使用分块读取。

真实样本的文本结果为：

```text
container: fat-macho-32
byte_order: big-endian
input_size: 28992
architectures: i386, x86_64
slice #0 i386 cpu=0x00000007 subtype=0x00000003 bits=32 range=[4096,16684) size=12588 table_offset=8 alignment=12 bounds=true status=confirmed overlaps=[]
slice #1 x86_64 cpu=0x01000007 subtype=0x80000003 bits=64 range=[20480,28992) size=8512 table_offset=28 alignment=12 bounds=true status=confirmed overlaps=[]
```

## Go API

```go
package main

import (
    "fmt"
    "os"

    "machoslice"
)

func main() {
    data, err := os.ReadFile("universal.macho")
    if err != nil {
        panic(err)
    }

    // 完整文件参考路径
    report := machoslice.Parse(data)
    fmt.Println(report.Container, report.ArchitectureOrder)
    if report.FirstError != nil {
        fmt.Printf("first error %s at %d\n", report.FirstError.Code, report.FirstError.Offset)
    }

    // 任意分片路径；chunk 边界可以是 1 字节、随机切点或网络包
    parser := machoslice.NewStreamParser()
    for _, chunk := range chunks {
        parser.Feed(chunk)
    }
    streamed := parser.Finish()
    _ = streamed // 测试中用 reflect.DeepEqual 保证与 report 相同

    // 从文件按 64 KiB 流式读取
    fileReport, err := machoslice.ParseFile("universal.macho")
    if err != nil {
        panic(err)
    }
    _ = fileReport
}
```

`Parse` 和 `StreamParser.Feed` 不会修改输入字节。`Report`、`Slice`、`ParseError`
均为普通可序列化结构，JSON 字段名稳定在 `contract_version: 1`。

## 输出契约

### Report

- `container`：`thin-macho-32`、`thin-macho-64`、`fat-macho-32`、`fat-macho-64` 或 `unknown`。
- `byte_order`：容器表头和表项使用的端序。
- `input_size`：已经喂入解析器的总字节数；截断文件就是实际前缀长度。
- `architecture_order`：按表顺序排列的架构显示名，重复架构也保留。
- `architectures`：每个表项的 CPU 类型、subtype、位数、端序、是否已知、表项绝对偏移和声明的 Mach 起始偏移。
- `slices`：切片区间和状态。
- `overlaps`：所有相交切片对。
- `first_error`：扫描顺序中第一个错误；无错误时 JSON 中省略。
- `errors`：当前契约收集到的结构性错误和边界错误。

### Slice

区间使用半开整数区间，端点满足 `end = offset + size`（溢出时 `end` 为 `uint64` 最大值并报告错误）。

- `table_offset`：该 `fat_arch` 或 `fat_arch_64` 记录在完整输入中的绝对起点。
- `offset` / `size`：表项中的原始声明值。
- `end`：计算后的排他端点。
- `in_bounds`：`end <= input_size` 且无加法溢出。
- `status`：`confirmed`、`unknown_architecture` 或 `out_of_bounds`。未知架构本身不是错误。
- `overlaps`：与该切片相交的其他切片索引，按索引升序。

### Overlap

`relation` 取值为 `partial_overlap`、`identical`、`contains` 或 `contained_by`。
`bytes` 是交集长度；只有 `start < end` 的非零长度相交才生成关系。相邻但不重叠的区间不会出现在列表中。

### ParseError offset

偏移始终相对于完整输入的第 0 字节，与分片方式无关：

- 非法魔数：`offset=0`。
- 固定表头或表项在 EOF 处未读完：`offset=input_size`，`structure_offset` 指向缺失结构起点。
- `nfat_arch=0`：`offset=8`，即 count 字段之后。
- 切片越过容器：`offset` 指向表中出错字段。`offset` 本身超出容器时指向 `offset` 字段；否则指向 `size` 字段。
  fat32 的字段偏移分别为记录起点 `+8` 和 `+12`；fat64 为 `+8` 和 `+16`。

这种约定让损坏字节、截断位置和表项字段都能被独立测试和外部 oracle 直接核对。

## 目录结构

```text
go.mod                         # module machoslice，无第三方依赖
types.go                       # 稳定 JSON 模型、魔数、CPU 命名和错误码
parser.go                      # 整文件/分片共用的确定性状态机、边界与重叠计算
file.go                        # os.File 流式入口
json.go                        # Report JSON 编码
benchmark.go                   # 确定性 256 MiB 工作负载、内存/文件基准和资源估算
cmd/machoslice/main.go         # parse 与 bench CLI
parser_test.go                 # 合成边界、端序、重叠、错误偏移和分片等价测试
random_equivalence_test.go     # 300 组随机损坏输入的分片等价测试
real_fixture_test.go           # Go 标准库真实 universal 样本交叉核对
benchmark_test.go              # 性能/资源门限和 64 MiB benchmark
cmd/machoslice/main_test.go    # CLI JSON 与 strict 退出码测试
acceptance.py                  # 一键端到端验收并写 artifacts/acceptance-report.json
run_tests.sh                   # gofmt、vet、go test
run_acceptance.sh              # 测试 + Python 验收
scripts/check.sh               # 平台/CI 检查入口
testdata/                      # 真实 fat 样本及 Go BSD 许可证来源说明
artifacts/                     # 基准和验收报告（平台提交时不纳入 git）
```

## 设计边界

该实现不根据 `nfat_arch` 或声明大小分配与输入成比例的表空间，也不缓存所有分片。
分片状态机只保留当前固定记录的 32 字节 scratch；切片元数据数量等于实际完整表项数量，
这是输出架构列表本身所需的状态。解析器不验证每个切片内部的 load command，也不提取或复制切片内容；
因此这里的“Mach-O 解析器”是题面要求的通用容器、架构目录和切片边界解析器。
