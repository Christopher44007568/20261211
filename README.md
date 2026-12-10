# hull_batch

一个零第三方依赖的 C++17 二维凸包批处理库和命令行程序。它面向多个独立批次，
保留原始输入编号，对重复坐标、严格共线、空集合、极小坐标差和完整 `int64_t`
坐标范围给出确定性结果。

## 语义约定

输入点的编号从 `0` 开始，等于点在批次中的输入位置。JSON 中是 `points`
数组下标，行格式中是每个 `x y` 对的顺序。

默认规范输出采用常见的单调链约定：

- 输出为逆时针循环序列；
- 起点是按 `(x, y, id)` 排序后的最小点；
- 默认 `strict` 模式只返回严格凸包角点，位于边内部的共线点不进入 `ids`；
- `boundary` 模式返回凸包边界上的全部不同坐标点，并保持规范循环顺序；
- 精确重复坐标默认只保留编号最小的代表点；`duplicates=all` 会把该坐标上的
  全部原始编号按编号升序展开；
- 空批次返回空数组；一个点返回 `[0]`；两个点返回按 `(x, y, id)` 排序的两个编号；
- 所有共线判定都使用精确叉积符号，不使用 epsilon。整数 `int64_t` 路径通过
  64 位差值和无符号 128 位乘积处理，覆盖 `LLONG_MIN` 到 `LLONG_MAX`，不会把
  近似共线当作严格共线。浮点坐标使用 `long double` 直接计算叉积符号。

`boundary` 模式遇到所有点共线的退化批次时，返回沿直线的规范字典序；`strict`
模式对共线集合只返回两个端点。

每次调用 `compute_hull` 或 `process_batches` 都在函数内部创建排序和扫描状态。
`Options` 随每个 `Batch` 传入，没有全局共线策略或跨批次缓存，因此前一批选择
`boundary` 不会影响后一批的 `strict` 结果。

## 目录

- `include/hull_batch/hull_batch.hpp`：模板化核心算法、批次接口和内存优化的
  带编号记录入口。
- `include/hull_batch/json_min.hpp`：命令行使用的小型 JSON 解析器。
- `src/hull_cli.cpp`：文本行格式和 JSON 命令行入口。
- `tests/hull_tests.cpp`：无第三方测试框架的原生边界与随机不变量测试。
- `tests/acceptance.py`：独立 Python Andrew 参考差分、端到端 CLI、性能和内存门禁。
- `bench/hull_bench.cpp`：快速实现、逐点增量对照、计时和 `/proc/self/status`
  峰值 RSS 探针。
- `Makefile` 和 `run_tests.sh`：构建、测试和完整验收入口。

## 构建与验证

需要支持 C++17 的 `g++` 或 `clang++`，以及 Python 3。

```sh
make test          # 编译并运行原生测试
make bench         # 运行 20,000 点性能门禁，低于 6x 时返回非零
make memory        # 运行 10,000,000 点峰值内存探针
python3 tests/acceptance.py
./run_tests.sh     # 干净构建后运行完整验收
```

`tests/hull_tests.cpp` 当前执行 241,695 项断言，覆盖手工边界、300 组随机排列、
CCW 左转和所有输入点位于有向边左侧的几何不变量。`tests/acceptance.py` 使用
独立 Python Andrew 参考对 240 个随机、共线、重复、小坐标差和极端整数批次做
逐编号差分，并验证 JSON、行格式和批次隔离。

最近一次完整验收记录在 `artifacts/acceptance-report.json`。在当前共享 Linux
容器、`g++ 13`、`-O2` 下，20,000 个抛物线凸包点的结果为：

```text
fast median:                 0.002405572 s
point-by-point incremental:  1.177574606 s
speedup:                     489.520x
required speedup:            6x
```

性能基准中的逐点增量实现逐个加入点并修复当前循环凸包；抛物线数据中所有点都是
凸包顶点，对照路径呈二次复杂度，快速路径使用排序加线性扫描。报告同时保存
校验和，防止编译器消除计算。

内存门禁使用 `hullbatch::IndexedPoint<int64_t>` 记录，每条输入记录包含
`x`、`y` 和顶点 `id`，大小为 24 字节。10,000,000 点的报告为：

```text
input record bytes:   240,000,000
peak RSS:             282,288,128
RSS / input records:  1.17620
limit:                1.2
```

该探针通过 `compute_strict_hull_ids_in_place` 原地排序记录并把凸包前缀压缩到
同一记录数组；返回的 ID 向量是额外输出缓冲。报告也保留了纯坐标
`Point<int64_t>` 路径的坐标载荷和 RSS 字段，便于按不同输入口径复核。

## 库用法

```cpp
#include "hull_batch/hull_batch.hpp"

using namespace hullbatch;

std::vector<Point<long long>> points = {
    {0, 0}, {1, 0}, {2, 0}, {2, 1}, {1, 1}, {0, 1}
};

Options strict_options;
strict_options.collinear = CollinearMode::StrictVertices;
auto strict = compute_hull(points, strict_options);
// strict.ids == {0, 2, 3, 5}

Options boundary_options;
boundary_options.collinear = CollinearMode::AllBoundary;
auto boundary = compute_hull(points, boundary_options);
// boundary.ids == {0, 1, 2, 3, 4, 5}

std::vector<Batch<long long>> batches = {
    {points, boundary_options},
    {points, strict_options},
};
auto results = process_batches(batches);
```

需要更低临时内存时，可以使用显式带编号记录的原地入口：

```cpp
std::vector<IndexedPoint<long long>> records;
records.reserve(points.size());
for (uint32_t id = 0; id < points.size(); ++id) {
    records.push_back({points[id].x, points[id].y, id});
}
std::vector<uint32_t> hull_ids = compute_strict_hull_ids_in_place(records);
```

## 命令行格式

行格式第一行是批次数 `B`。每个批次先给点数 `n`，随后是 `n` 对坐标，坐标之间
用空白分隔：

```text
2
4
0 0
1 0
1 1
0 1
0
```

默认输出每行一个批次：

```text
0 4 0 1 2 3
1 0
```

JSON 输入支持单批次 `{"points": [[x, y], ...]}` 或多批次
`{"batches": [{"points": [...], "mode": "strict|boundary",
"duplicates": "lowest|all"}]}`。命令行全局参数也可以指定默认策略：

```sh
./build/hull_batch --input input.txt --output output.txt
cat batches.json | ./build/hull_batch --output-format json --mode boundary
./build/hull_batch --input batches.json --output result.json
```

实际参数是 `--input-format json` 或让程序根据首个非空白字符自动识别 JSON；
`--output-format json` 输出包含每个批次的编号、数量、模式、退化标志、面积
两倍值和 `ids`。使用 `--help` 可查看完整参数。
