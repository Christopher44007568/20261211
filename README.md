# text_rope

零第三方依赖的 C++17 不可变文本 rope。它把文本表示为共享叶块与 AVL 平衡内部节点组成的持久 DAG，提供拼接、切片、字符索引、独立顺序阅读器和内存统计。

所有字符位置和区间内容都按 `std::string` 的 `char` 码元位置定义。UTF-8 文本会按字节与连续字符串逐字节一致，不会把 UTF-8 多字节字符拆开后产生不同结果。

## 交付内容

- `include/text_rope/rope.hpp`：仅头文件实现，命名空间 `rope`，同时提供 `text_rope` 命名空间别名。
- `tests/test_rope.cpp`：无第三方测试框架的差分、边界、随机属性、共享身份、阅读器隔离和并发测试。
- `benchmarks/bench_rope.cpp`：p50/p90/p99/max 延迟、内存比例、正确性抽检和 JSON 报告。
- `scripts/run_acceptance.sh`：构建、全量测试、性能门禁、ASan/UBSan、TSan 和汇总报告。
- `artifacts/acceptance-report.json`：最近一次完整验收结果。

## 快速使用

```cpp
#include "text_rope/rope.hpp"

using namespace rope;

Rope left("hello ");
Rope right(std::string("rope"));
Rope all = concat(left, right); // 或 left + right

char ch = all.at(6);           // 'r'，越界抛 std::out_of_range
Rope head = all.slice(0, 5);  // "hello"
std::string contiguous = all.to_string();

Reader reader = all.reader();
while (!reader.eof()) {
    std::string chunk = reader.read(64);
    // 每个 Reader 都有独立位置
}
```

`slice(offset, length)` 使用半开区间 `[offset, offset + length)`。`length` 默认为 `npos`，表示到末尾。偏移超过 `size()` 时抛出 `std::out_of_range`。长度超过剩余字符时按 `std::string::substr` 规则截断。`slice(offset, 0)` 和 `slice(size(), npos)` 返回空 rope。

## 语义与不变量

- 拼接和切片返回新的不可变 rope，不修改输入 rope 或任何共享节点。
- 未被区间覆盖的子树通过原子引用计数共享。切片只可能复制至多两个边界叶块的子串，不会复制整个区间。
- 同一个叶节点可以在多个位置或多个 rope 中重复出现。索引、切片和遍历通过父节点保存的长度定位，因此重复索引和跨块边界始终返回同一个字符。
- 每个 `Reader` 持有自己的 `Rope` 句柄和游标。多个线程可以同时读取同一个 `const Rope`，也可以分别创建 Reader 交错读取，游标不会互相影响。
- 节点内容在发布后不可变。引用计数使用 C++ 原子操作，支持并发复制和释放共享子图。
- 空 rope 用空根表示。空切片有独立的 `Reader` 状态，对空 Reader 调 `read_char()` 会抛出 `std::out_of_range`。

## 复杂度

设平衡树高度为 `H`，叶块数量对应的 AVL 高度为 `O(log N)`。

| 操作 | 结构复杂度 | 额外文本复制 |
| --- | --- | --- |
| `at(index)` / `operator[]` | `O(H)` | 无 |
| `concat(a, b)` | `O(H_a - H_b)` 量级的 AVL join，通常 `O(log N)` | 无 |
| `slice(offset, length)` | `O(H)` 次 split/join 和节点分配 | 至多两个边界叶块子串 |
| `to_string()` / `Reader::read(n)` | `O(H + k)` | 结果区间 `k` 字节 |
| `memory_info()` | 遍历可达 DAG，唯一节点用集合去重 | 无 |

实现使用紧凑节点布局。`Node` 基类和 `InternalNode` 固定部分均为 16/32 字节，`LeafNode` 固定头为 32 字节，字符数据附加在同一次分配中。叶块不再为每个文本另建 `std::string` 堆分配，减少分配器开销和缓存碎片。

## 构建和验证

```bash
./build.sh
./run_tests.sh
./scripts/run_acceptance.sh
```

也可以使用 Make 或 CMake。

```bash
make test
make bench

cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j
ctest --test-dir build-cmake --output-on-failure
```

单独运行基准并输出 JSON。

```bash
./build/bench_rope \
  --block-bytes 4096 --blocks 2048 \
  --warmup 3000 --repeats 20000 \
  --json-out artifacts/benchmark-default.json
```

常用参数还包括 `--p99-limit-us`、`--memory-limit` 和 `--no-verify`。基准会在计时前用连续 `std::string` 校验整根和 512 个随机切片。

## 最近实测结果

环境为 Ubuntu 24.04、g++ 13.3.0、AMD Ryzen 7 9700X、16 个逻辑核。完整验收由 `scripts/run_acceptance.sh` 执行，结果见 `artifacts/acceptance-report.json`。

默认门禁工作负载为 2048 个 4096 字节块，共 8 MiB。20000 次采样的结果为。

| 操作 | p50 | p99 | 门禁 |
| --- | ---: | ---: | ---: |
| 大 rope 拼接小叶块 | 0.290 us | 0.300 us | `< 30 us` |
| 两个 4 MiB 半根拼接 | 0.050 us | 0.110 us | `< 30 us` |
| 随机/块边界切片 | 1.340 us | 1.970 us | `< 30 us` |
| 空切片 | 0.020 us | 0.030 us | `< 30 us` |

该工作负载的 rope 可达分配统计为 8,552,408 字节，输入文本为 8,388,608 字节，比例 `1.0195`，低于 `1.5`。

另一个 1 MiB、4096 个 256 字节块的小颗粒工作负载中，随机切片 p99 为 `1.170 us`，内存比例为 `1.3125`。更短的独立叶块会增加节点元数据占比，因此验收同时保留 4 KiB 和 256 B 两种块粒度证据。

测试覆盖包括。

- 空默认 rope、空字符串、空 `const char*`、零长度切片和末尾空切片。
- 20 种包含 `0、1、2、3、5、8、13、21、34、55、89、144、233、377、610、987、1597、4096、4097` 的块长度，含重复零长度边界。
- 总计约 4180 个字符的逐位置比较，以及固定长度和 5000 个随机区间比较。
- 1200 组随机块序列、每组 24 轮追加和切片，共数万次结构差分。
- 300000 字符超长共享前缀，并断言切片结果复用同一个叶节点指针。
- 513 次重复同一叶节点，断言 513 个叶引用只对应 1 个唯一叶节点。
- 重复引用整个内部子树的 DAG 身份检查。
- 三个交错 Reader、Reader 拷贝、重置、EOF 和空切片 Reader 独立性。
- 16 线程、每线程 1200 次的索引、切片、顺序读取和边界查询。
- ASan + UBSan 全量测试无错误和泄漏，ThreadSanitizer 全量并发测试无数据竞争。

## 目录说明

| 路径 | 作用 |
| --- | --- |
| `include/text_rope/rope.hpp` | rope、Node、Reader、MemoryInfo 和结构校验实现 |
| `tests/test_rope.cpp` | 正确性与并发测试入口 |
| `benchmarks/bench_rope.cpp` | 延迟和内存门禁基准 |
| `scripts/run_acceptance.sh` | 一键验收 |
| `scripts/check_benchmark.py` | 校验单个基准 JSON 门禁 |
| `scripts/acceptance_report.py` | 汇总日志和 JSON 为验收报告 |
| `artifacts/` | 构建、测试、Sanitizer、基准和验收报告产物 |
