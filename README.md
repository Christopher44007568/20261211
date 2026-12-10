# 精确滑动中位数（Sliding Exact Median）

这是一个零第三方依赖的 C++17 工程，用于从连续数据流或批量序列中计算滑动数据范围的精确中位数。核心不使用近似分位、直方图估计或采样排序，每个输出都对应目标范围完整排序后的中间值或两个中间值的 IEEE 均值。

## 需求覆盖

| 要求 | 实现与验证 |
| --- | --- |
| 范围长度奇偶变化 | `window` 支持任意正整数，内置测试覆盖 1、2、3、4、5、16、17、64、65、128、256 等奇偶长度。 |
| 重复数值 | 有序容器保留全部重复项；删除时只移除一个与离开值同序键的元素。随机测试包含小整数重复和大量同值窗口。 |
| 非有限项 | 默认 `canonical` 策略为所有 IEEE double 建立确定全序，顺序为负无穷、普通负数、负零、正零、普通正数、正无穷、统一归类的 NaN。`propagate` 策略在窗口含 NaN 时返回 NaN。 |
| 旧值移除 | 每个滑动位置使用序列中 `i-W` 的原值定位并删除，再插入新值。没有延迟墓碑、堆残留或按值计数的近似删除。 |
| 空范围 | C++ API 返回 `std::nullopt`，CSV 输出空行，JSON 输出 `null`。`RollingMedian(0)` 和 `rolling_medians(..., 0)` 始终表示空范围。 |
| 真实值零 | `0.0` 是有值结果，输出 `0` 或 `0.0`；空范围才是 `nullopt`、空行或 `null`。测试同时检查 `-0.0` 的符号位。 |
| 单值范围 | `W=1` 时每个结果就是当前值，C++ 与 Python 对拍覆盖全部位置。 |
| 连续批 | `RollingMedian` 可逐值或任意分块推送，测试用 `[1,3,2,5,1]` 切分并在每个批边界与完整窗口参考比较。 |
| 末范围 | 固定窗口结果数量为 `N-W+1`，测试和独立参考逐窗比较到最后一个起点。 |
| 10 倍吞吐 | 最终一键验收中 `N=120000、W=512、3 轮` 的中位加速比为 `167.9x`，优化路径约 `10.32M` 结果/秒，逐范围重排约 `63.4K` 结果/秒。 |
| 内存限制 | 热路径 `FixedWindowScanner` 只保留一个容量为 W 的连续 double 有序缓冲，实测 `ordered_buffer_bytes / (W * sizeof(double)) = 1.0`，低于 `1.2`。 |

## 语义定义

固定完整窗口模式处理长度为 W 的连续范围。对于输入 `x[0..N-1]`，第 `k` 个结果对应 `x[k..k+W-1]`，共有 `max(0, N-W+1)` 个结果。

滚动模式在每个输入位置后输出当前最近范围。位置 `i` 的范围长度为 `min(i+1, W)`，因此前 W-1 个位置是确定的前缀范围。W 为 0 时每个位置对应空范围。

奇数长度返回排序后的中间元素。偶数长度返回两个中间元素的标准浮点均值 `(left + right) * 0.5`。有限值和正负无穷按数值顺序排列。

NaN 没有天然数学序。默认 canonical 策略把所有 NaN 放在最高序键并返回规范化的 quiet NaN，保证同一输入在同一实现中结果确定。若调用方希望沿用数值污染语义，可选择 `propagate`，窗口中存在任意 NaN 时中位数为 NaN。工程不提供“丢弃非有限项”的隐藏行为，因为题面要求非有限项仍属于被排序的数据范围。

## 构建与测试

环境需要 `g++` 或兼容 C++17 编译器以及 Python 3。不需要联网下载依赖。

```bash
make test
make all
python3 acceptance.py
```

`run_all_tests.sh` 会清理构建目录、运行 40 余万项 C++ 断言，然后执行 Python 端到端验收。

```bash
./run_all_tests.sh
```

最近一次完整验收写入 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)。基准明细写入 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)，多窗口套件写入 [artifacts/benchmark-suite.json](artifacts/benchmark-suite.json)。

最终验收的单轮套件结果如下。W=16 时两侧都只有微秒级固定开销，因此相对倍数较低，验收门限只对 W≥64 的代表性范围强制 10 倍。

| 窗口 W | 加速比 | 内存比 |
| ---: | ---: | ---: |
| 16 | 5.12x | 1.00 |
| 64 | 24.91x | 1.00 |
| 256 | 89.83x | 1.00 |
| 1024 | 262.77x | 1.00 |

## 命令行示例

示例数据位于 [examples/sample.csv](examples/sample.csv)。计算 W=4 的完整滑动中位数。

```bash
./build/sliding-median run \
  --input examples/sample.csv \
  --window 4 \
  --mode complete \
  --format csv
```

输出为

```text
7
3.5
7
3.5
3.5
4.5
4.5
9
7.5
```

也可以从标准输入读取，token 可用换行、逗号或空白分隔，并支持 `nan`、`inf`、`-inf`。

```bash
printf '1\n2\n3\n4\n5\n' | ./build/sliding-median run --window 3
```

输出 JSON 时，空范围是 `null`，NaN 和无穷分别输出为 `NaN`、`Infinity`、`-Infinity`。

```bash
./build/sliding-median run --input examples/sample.csv --window 2 --format json
```

运行与逐范围重排的对比基准。

```bash
./build/sliding-median bench --n 120000 --window 512 --rounds 3 \
  --output artifacts/benchmark-report.json
```

## C++ API

头文件是 [include/sliding_median/sliding_median.hpp](include/sliding_median/sliding_median.hpp)。

```cpp
#include "sliding_median/sliding_median.hpp"

using namespace sliding_median;

std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};

// One result for every complete W=3 window.
std::vector<std::optional<double>> medians =
    fixed_window_medians(values, 3, NaNPolicy::CanonicalOrder);

// Stateful continuous batches.
RollingMedian tracker(3);
for (double value : values) {
    tracker.push(value);
    std::optional<double> current = tracker.median();
}

// Exact one-range reference used by tests.
std::optional<double> one_shot = median_of_range(values);
```

## 实现方式

热路径先排序首个 W 元素。每次滑动时，用总序键二分找到离开值的一个等价元素并从连续 `vector<double>` 中删除，再用二分找到新值位置并插入。容器在构造时 `reserve(W)`，稳态更新不会重新分配。

该方法避免每个窗口都执行一次完整 `O(W log W)` 排序。单次滑动包含两次二分和连续数组移动，复杂度为 `O(log W + W)`，空间为 `O(W)`。在题面给出的相对性能门限和常用窗口规模下，缓存友好的连续移动比逐窗口复制并排序快两个数量级。

Python 验收脚本使用与 C++ 独立编写的 IEEE 位序映射和 `sorted` 参考，逐位置比较长度、空值、普通浮点值、零、NaN 符号类别和无穷符号。C++ 单元测试还在 5000 个含重复值与非有限项的确定性序列上，对 W 从 1 到 256 的每个窗口进行内部全量排序对拍。

## 目录结构

- `include/sliding_median/sliding_median.hpp`：精确窗口、流式 tracker、全序键和中位数计算。
- `src/cli.cpp`：`run` 与 `bench` 命令、CSV/JSON 解析和输出。
- `tests/test_sliding_median.cpp`：边界、随机对拍、分块、非有限项和内存容量测试。
- `acceptance.py`：构建、端到端独立参考、性能门限和报告生成。
- `run_all_tests.sh`：一键清理、C++ 测试和 Python 验收。
- `examples/sample.csv`：CLI 示例输入。
- `artifacts/`：本地测试日志、验收报告和基准报告。
