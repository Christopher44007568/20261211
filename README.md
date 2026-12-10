# zfn — 流式 Zstandard 帧导航器

`zfn` 是一个零第三方依赖的 C11 组件，用于在任意网络分片到达的连续字节流中定位
Zstandard 帧和 Skippable Frame，解析帧头、窗口、字典编号、块数量与可选内容摘要。
它只做线格式导航和结构校验，不解压块内容、不缓存整份文件，因此分片方式不会改变
任何帧边界或字段值。

## 核心保证

- **坏包重同步**：严格顺序解析失败后进入有界恢复扫描；候选 magic 必须继续通过
  帧头、块头和声明长度的完整结构导航，才会被接受为下一帧。
- **下一帧起点不漂移**：所有偏移都是相对流首字节的绝对偏移；坏包区间记录为
  `[bad.start, next_frame.start)`，相邻合法帧的 `start_offset` 始终是真实 magic 位置。
- **分片等价**：同一输入按整块、逐字节、固定块或随机块喂入时，事件顺序、偏移、
  窗口、字典 ID、FCS、校验和、块计数和指纹完全一致。
- **空帧/重复帧状态**：空内容帧设置 `empty`；完全相同的帧通过长度加 XXH64 指纹
  和固定容量近期环识别，并给出 `duplicate_of_index`。
- **资源与速度同时达标**：导航器对象当前为 `3608` 字节，低于 `128 KiB`；热路径
  不按输入长度增长堆分配。最终干净验收中，128 MiB、64 KiB 喂入块的 best-of-3
  基准为 `22936.1 MB/s`（约 `22.9 GB/s`），远高于 `400 MB/s` 验收门限
  （见 `artifacts/benchmark-report.json`）。
- **延迟字段**：帧记录在最后一个块和可选 checksum 全部消费后才发布，因此 checksum
  这类位于帧尾的字段可以晚于帧起点输出，但不会产生半成品帧记录。

## 需求映射

| 题面要求 | 实现与验证 |
| --- | --- |
| 坏包夹在连续流中定位下一帧 | `src/zfn.c` 的 `P_RECOVER` 扫描 Zstd/Skippable magic；失败候选计入 `rejected_candidates`，接受候选后先发布 `bad_packet` 再发布带 `recovered` 标志的 `frame`；失败点前 3 字节保留在滑窗中，覆盖失败头字节与下一 magic 重叠的边界 |
| 窗口信息随分片恒定 | 按 RFC 8478 解析 Window Descriptor；单段帧使用 FCS 作为 Window Size；C 测试覆盖 `1920`、`2^41` 和真实 `--long=20` 帧 |
| 字典编号恒定 | 支持 DID flag `0/1/2/3` 对应 `0/1/2/4` 字节；覆盖 `255`、`0x1234`、`0x12345678` 和真实字典 ID `4242`、`3000000000` |
| 块数量恒定 | 解析 24 位 Block Header，区分 raw/RLE/compressed/reserved；RLE 按 1 字节载荷跳过，raw/compressed 按 `Block_Size` 跳过；测试覆盖多块和真实 3/8 块帧 |
| 可选摘要恒定 | `Content_Checksum_Flag` 存在时在末块后读取 4 字节小端值；空帧 checksum 和真实 zstd checksum 均有断言 |
| 空帧明确状态 | 支持 FCS=0 的单字节 FCS 空帧、带 checksum 空帧和零长度 raw 块；JSON `empty=true` |
| 重复帧明确状态 | XXH64 整帧指纹 + 长度比较 + 128 项近期指纹环；真实 `tiny-check.zst` 连续重复被标记 `duplicate_of_index=1` |
| 400 MB/s | `bench/zfn_bench.c` 输出 JSON 报告并以 `best_mbps_decimal >= 400` 作为退出条件；最终验收实测最佳 `22936.1 MB/s` |
| 128 KB 以下常驻资源 | `zfn_navigator_size()` 返回固定状态大小 `3608`；C 测试断言 `< 131072`；核心无逐帧/逐块动态数组 |
| 后到字段可延迟输出 | 回调只在帧完整结束时收到 `ZFN_RECORD_FRAME`；checksum 已包含在最终记录中 |
| 禁止全文件扫描 | 库接口接收调用方提供的任意 chunk；CLI 固定 `fread` 缓冲区；恢复扫描也是流式逐字节状态机，不缓存整个坏包或文件 |
| 禁止伪造帧头 | 保留位 `bit3` 必须为 0；恢复候选必须完成头部和块链导航；`forged-header-between.bin` 中 `0x08` 伪造头被拒绝且不会成为 frame |
| 未知块不得越界算入下一帧 | Block type `3` 立即返回 `reserved_block_type` 并进入恢复，不使用其 21 位 size 做载荷跳过；`unknown-block-oversize.bin` 使用 `0xFFFFFF` 最大保留头验证下一帧偏移不变 |

## 恢复语义

正常情况下，导航器从一个已确认的帧边界开始读取 4 字节 magic：

- `0xFD2FB528`（线字节 `28 B5 2F FD`）：Zstandard 帧。
- `0x184D2A50..0x184D2A5F`（线首字节 `50..5F 2A 4D 18`）：Skippable Frame，
  随后读取 4 字节 little-endian `Frame_Size` 并跳过对应 User Data。

当头部保留位非法、块类型为 reserved、或流在结构中途结束时：

1. 若当前位于一个已开始的帧，坏包起点取该帧 magic 的绝对偏移；若在帧边界遇到
   非 magic 字节，坏包起点取期望帧边界。
2. 导航器进入恢复模式，在后续分片流中维护跨 chunk 的 4 字节 magic 匹配历史。
3. 每个候选 magic 都按完整帧结构试导航：计算帧头长度、读取可选字段、遍历块头、
   按类型计算真实编码载荷长度、处理末块和 checksum/Skippable 长度。
4. 候选成功到达声明终点后，它就是下一帧；此前所有无法导航的字节合并为一个
   `bad_packet`，其 `end_offset` 等于下一帧 `start_offset`。
5. 候选失败只增加 `rejected_candidates`，不会发布 frame，也不会改变最终合法帧偏移。

恢复扫描在候选头部或块头校验失败时，会把失败点之前最近的 3 个逻辑字节放回 magic
滑窗。因此即使被拒绝的帧头字节本身同时是相邻下一帧 magic 的首字节，下一帧起点仍
是真实 magic 位置，不会从失败头部之后开始。

对于一个本身合法的帧，其 raw/compressed/RLE 载荷中即使出现 magic 字节，也仍属于
块数据；导航器依据声明长度跳过，不会把载荷内部字节误判为帧边界。只有当前帧结构
已经失败后，恢复扫描才会重新寻找 magic。

## 构建与验收

```bash
# 一键：生成夹具 -> 构建 -> C 测试 -> ASan/UBSan -> CLI 矩阵 -> 性能/内存门禁
./run_tests.sh

# 或直接运行 Python 编排（仅标准库 + 本机 C 编译器）
python3 run_all_tests.py

# 常用 Make 目标
make all
make test
make sanitize
make bench
```

一键脚本会写入：

- `artifacts/test.log`：C 回归结果，当前 `1646 checks, 0 failures`。
- `artifacts/asan.log`：静态 ASan+UBSan 全量回归，同样 `1646 checks, 0 failures`。
- `artifacts/final-acceptance-release.log`：最终干净验收的完整阶段输出。
- `artifacts/benchmark-report.json`：吞吐、状态大小和门禁结果。
- `artifacts/run-summary.json`：所有阶段的机器可读摘要。

## CLI

```bash
# 人类可读记录；摘要写入 stderr
./build/zfn tests/fixtures/real/concat-mixed.zst

# JSONL 事件，最后一行是 summary；适合跨分片差分和自动化验收
./build/zfn --json --chunk-size 1 tests/fixtures/streams/bad-garbage-between.bin

# 从标准输入读取，并模拟 64 KiB 网络分片
cat frame-stream.zst | ./build/zfn --json --chunk-size 65536 -

# 查看帮助
./build/zfn --help
```

常用选项：

- `--json` / `--jsonl`：输出 JSON Lines。
- `--text`：默认人类可读格式。
- `--chunk-size BYTES`：调用方读取/喂入粒度，范围 `1..67108864`。

退出码：

- `0`：所有输入均为完整可导航记录，且没有坏包。
- `2`：参数或 API/喂入错误。
- `3`：流中存在坏包、恢复区间或截断（即使坏包后已成功定位下一帧）。
- `4`：文件读取错误。

故障流示例的 JSON 顺序为：合法 frame、`bad_packet`（`end_offset` 正好是下一帧
起点）、下一合法 frame。逐字节和 64 KiB 分块输出的记录 JSON 完全一致。

## C API

```c
#include "zfn/zfn.h"

static void on_event(void *user_data, const zfn_event *event) {
    if (event->kind == ZFN_RECORD_FRAME) {
        const zfn_frame_info *frame = &event->record.frame;
        printf("frame %llu [%llu,%llu) blocks=%llu window=%llu dict=%u\n",
               (unsigned long long)frame->index,
               (unsigned long long)frame->start_offset,
               (unsigned long long)frame->end_offset,
               (unsigned long long)frame->block_count,
               (unsigned long long)frame->window_size,
               frame->dictionary_id);
    } else {
        const zfn_bad_packet_info *bad = &event->record.bad_packet;
        printf("bad [%llu,%llu) %s@%llu\n",
               (unsigned long long)bad->start_offset,
               (unsigned long long)bad->end_offset,
               bad->reason,
               (unsigned long long)bad->error_offset);
    }
}

zfn_options options;
zfn_options_default(&options);
options.on_event = on_event;

zfn_navigator *navigator = zfn_create(&options);

uint8_t chunk[65536];
size_t n;
while ((n = read_some_chunk(chunk, sizeof(chunk))) > 0) {
    zfn_feed(navigator, chunk, n);
}
zfn_finish(navigator);
zfn_destroy(navigator);
```

回调中的 `const zfn_event *` 只在回调期间有效；需要长期保留时复制所需字段。
库也提供一次性缓冲区便捷接口 `zfn_scan_buffer()`，但流式接口是资源预算和分片
等价性的主要验收路径。

## 偏移与状态契约

- 所有偏移均从零开始，相对于送入导航器的完整逻辑字节流。
- 合法帧记录使用半开区间 `[start_offset, end_offset)`。
- 坏包记录使用 `[start_offset, end_offset)`；夹在两帧之间时 `end_offset` 等于
  下一合法帧的 `start_offset`。
- `zfn_frame_info.flags` 使用位标志表示空帧、重复、恢复后帧、是否有字典 ID、
  是否有 checksum、是否单段、是否有 FCS。
- `fingerprint` 是整帧字节的 XXH64；`duplicate_of_index` 指向近期环中第一个相同
  长度和指纹的帧序号。
- `zfn_navigator_size()` 返回固定状态对象大小；核心不为历史帧或块载荷分配内存。

## 测试夹具

- `tests/test_zfn.c`：1646 项断言，覆盖全部头部组合、窗口公式、四种 DID/FCS
  编码、raw/RLE/compressed 块计数、拼接、Skippable、空帧、重复帧、五类坏包恢复、
  失败头与下一 magic 重叠、随机分片差分、99 个截断前缀的逐字节一致性、资源上限和
  基础 API。
- `tools/generate_fixtures.py`：纯标准库生成 9 个确定性场景到
  `tests/fixtures/streams/`，包括垃圾包、reserved block、最大 21 位未知块、
  伪造保留头、多重坏包和首尾垃圾。
- `tests/fixtures/real/`：用官方 `zstd 1.5.5` 生成并固化的真实语料，包括空帧
  （带/不带 checksum）、小压缩帧、3 块随机数据帧、长窗口 8 块帧、字典 ID
  `4242` 与 `3000000000`、混合拼接和连续重复帧。重新生成这些真实语料需要
  本机 `zstd`，但构建和测试不依赖它。
- `bench/zfn_bench.c`：生成固定双 64 KiB raw block 帧流，按指定 chunk/runs
  计时，并校验帧数、块数和门禁后写 JSON。

## 目录

```text
include/zfn/zfn.h          公共 C ABI、事件和记录结构
src/zfn.c                  增量状态机、恢复扫描、重复指纹和 finish 契约
src/zfn_xxh64.h            单头 XXH64（仅用于重复帧指纹）
src/zfn_cli.c              scan CLI、JSONL/文本输出和分片参数
tests/test_zfn.c           C 回归与差分测试
tools/generate_fixtures.py 确定性故障流生成器
tests/fixtures/real/       官方 zstd 生成的小型真实语料
tests/fixtures/streams/    合成边界与故障场景及 manifest
bench/zfn_bench.c          吞吐/内存门禁基准
run_all_tests.py           一键构建、测试、矩阵和性能验收
run_tests.sh               上述 Python 验收的 shell 入口
Makefile                   构建、测试、sanitizer 和 bench 目标
```

## 范围说明

`zfn` 是帧导航器，不是 Zstandard 解码器：它不实现熵解码、不重建原始内容，也不
根据解压结果验证 Content Checksum。它负责准确定位和描述帧/块结构，并保留帧尾
checksum 字段供上层解码器或校验组件使用。所有线格式长度均经过边界检查；非法
reserved block、截断和伪造头部会产生稳定错误/坏包记录，而不会导致越界访问。
