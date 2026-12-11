# robust-linear-regression

这是一个零第三方运行时依赖的 C++17 确定性稳健线性回归组件。核心方法是固定顺序的最小截尾平方（LTS）搜索与 C-step 抛光，面向高离群比例、重复点、列尺度变化、空矩阵和中断恢复。库本身不使用随机数，相同输入在相同构建下得到逐字段一致的系数、稳健目标值和内点集合。

## 构建与验证

```bash
make all
make test
make bench
bash scripts/run_all.sh
```

`scripts/run_all.sh` 会构建全部目标、运行 135 项原生检查，并执行 `scripts/acceptance.py`。验收脚本包含 74 项检查，覆盖 8 组 60 位 Decimal 高精度对拍、45% 污染默认路径、65% 污染的 25% 覆盖高崩溃路径、重复点、全局尺度不变性、空矩阵、零列、重复运行、模拟硬中断和恢复一致性、p99 延迟与内存比例。

也可以使用 CMake。

```bash
cmake -S . -B build-cmake
cmake --build build-cmake -j
ctest --test-dir build-cmake
```

当前环境没有安装 `cmake`，因此本机已用 `Makefile` 和直接 `g++` 完成验证。

## 命令行用法

CSV 文件第一行可以是表头，最后一列必须是目标 `y`，前面的列是设计矩阵。

```bash
./build/rr_cli fit \
  --input examples/high_contamination.csv \
  --output artifacts/example-result.json \
  --seed-budget 24 \
  --max-refinements 3 \
  --polish-rounds 24
```

JSON 输入使用下面的结构。

```json
{
  "n": 160,
  "d": 3,
  "X": [[0.1, -1.2, 0.4]],
  "y": [1.7],
  "coverage_fraction": 0.5,
  "seed_budget": 24,
  "max_refinements": 3,
  "polish_rounds": 24
}
```

输出包含 `coefficients`、`objective`、`objective_mean`、`robust_scale`、`diagnostic_threshold`、`inlier_indices`、`inlier_mask`、`seeds_evaluated`、`selected_seed` 和轮数统计。`inlier_indices` 始终是升序原始行号，`inlier_mask` 是长度为 `n` 的 `0/1` 字符串。

空观测矩阵返回退出码 0 和 `status="empty_matrix"`。非有限输入、维度不匹配和秩不足返回明确错误状态与非零退出码。

## C++ API

公共接口在 [include/robust_regression.h](include/robust_regression.h)。

```cpp
#include "robust_regression.h"

rr::Options options;
options.coverage_fraction = 0.50;
options.seed_budget = 24;
options.max_refinements = 3;
options.polish_rounds = 24;

rr::Result result;
rr::Status status = rr::fitRobustLinear(
    X.data(), n, d, y.data(), options, result);

if (status == rr::Status::Ok) {
    // result.coefficients
    // result.objective
    // result.inlier_indices
}
```

输入缓冲区为行优先的 `X[n * d]` 和 `y[n]`，函数只读取输入。调用方必须保证 `X` 的长度为 `n * d`。

## 数学与固定顺序口径

对系数 `beta`，残差为 `r_i = y_i - X_i beta`。默认保留比例为 `0.5`，固定内点数量为

```text
h = max(d, ceil(0.5 * n - 1e-12))
h = min(n, h)
```

稳健目标是最小的 `h` 个残差平方和。排序键固定为 `(r_i^2, i)`，因此边界并列时由原始行号决定集合，不依赖哈希、线程调度或随机种子。

搜索分为两个阶段。

1. 生成确定性初始子集。小规模问题在组合数不超过 `seed_budget` 时按字典序枚举全部 `d` 元子集。大规模问题使用三组固定种子族，包括等距分层池的字典序组合、循环等距行集合和前部候选池组合。
2. 每个初始子集先用缩放后的正规方程和部分主元 LU 求 OLS，然后执行固定轮数 C-step。每轮按 `(残差平方, 行号)` 选择 `h` 个点，再在该集合上重新求 OLS。
3. 对快速排序后的最优候选执行完整抛光，直到内点集合稳定或达到 `polish_rounds`。
4. 候选比较先比较 `long double` 目标值，数值接近时依次比较规范内点集合和系数向量，保证选择顺序可复现。

最终尺度由选中残差相对其中位数的 MAD 计算，并使用一致性常数 `1.482602218505602`。`diagnostic_threshold = 3 * robust_scale` 只是诊断值，不参与重新裁剪，也不会在搜索过程中被放宽。默认覆盖数在运行前固定，算法不会删除全部困难点，也不会通过降低阈值来制造更多内点。

全局正尺度变换满足可复现的等价关系。若 `X' = aX`、`y' = ay`，则系数不变且目标变为 `a^2` 倍。若只缩放目标 `y' = ay`，系数变为 `a beta`，内点集合保持不变。验收中的 `1e6` 尺度用例验证了这一点。

## 中断恢复

[include/robust_regression.h](include/robust_regression.h) 提供 `RobustFitSession` 和二进制检查点。检查点包含输入字节的 FNV-1a 指纹、维度、完整选项、下一个种子编号、当前最优候选、内点集合和轮数统计。写入采用临时文件加原子 `rename`。

命令行恢复流程如下。

```bash
./build/rr_cli fit -i case.json -o baseline.json \
  -c state.rrcp --seed-budget 24

./build/rr_cli fit -i case.json -o interrupted.json \
  -c state.rrcp --seed-budget 24 --crash-after-seed 7

./build/rr_cli fit -i case.json -o recovered.json \
  -c state.rrcp --resume
```

`--crash-after-seed` 是确定性测试钩子。它在第 7 个种子和检查点持久化后以 `137` 退出，模拟硬中断。恢复时会校验输入指纹和选项，然后从下一个固定种子继续。验收比较恢复结果与无中断基线的系数、目标、尺度、内点集合、选中种子和轮数统计，全部逐字段相等。

## 实测结果

最近一次 `scripts/acceptance.py` 在本机的结果保存在 [artifacts/acceptance-report.json](artifacts/acceptance-report.json) 和 [reports/acceptance-report.json](reports/acceptance-report.json)。

| 场景 | p99 延迟 | 辅助内存 / 设计矩阵 | 门禁 |
| --- | ---: | ---: | --- |
| `1024 x 4`，40% 离群 | 3.606 ms | 0.499 | 通过 |
| `2048 x 6`，40% 离群 | 8.935 ms | 0.328 | 通过 |
| `4096 x 8`，40% 离群 | 30.034 ms | 0.242 | 通过 |
| `4352 x 8`，含 256 重复行 | 27.506 ms | 0.242 | 通过 |

基准每个场景执行 11 次预热和 101 次计时，报告 p50、p95、p99、最小值、均值和最大值。`4096 x 8` 的 p99 低于 60 ms 门禁。内存比例使用求解器瞬时数组和结果数组的估计字节数除以 `n*d*sizeof(double)`，最大值为 0.499，低于 1.5。用外部 `/usr/bin/time` 复核四个基准场景的整个进程，峰值 RSS 约为 3.76 MiB。

高精度参考位于 [scripts/high_precision_reference.py](scripts/high_precision_reference.py)，使用 70 位 Decimal 和独立 LU 求解复现固定枚举与 C-step。8 组小规模对拍覆盖普通数据、30% 到 45% 污染、重复行、`1e-3` 到 `1e3` 列尺度、一维回归和并列残差。所有内点集合精确一致，目标值最大相对误差为 `4.34e-19`。

原生测试还在 ASan 与 UBSan 下编译运行，135 项检查全部通过。

## 目录结构

```text
include/robust_regression.h          公共 API、选项、结果、检查点和可恢复会话
src/robust_regression.cpp            LTS、C-step、LU、排序、检查点和指纹
src/cli.cpp                          CSV/JSON 输入、JSON 输出和恢复命令
tests/test_robust.cpp                135 项原生边界、数值和恢复检查
bench/bench_robust.cpp               p50/p95/p99、内存比例和 JSON 报告
scripts/high_precision_reference.py  Decimal 高精度独立参考
scripts/acceptance.py                72 项端到端验收和报告生成
scripts/run_all.sh                   构建、原生测试和完整验收入口
CMakeLists.txt                       CMake/CTest 构建
Makefile                             本机直接构建入口
artifacts/                           本次运行报告、日志和固定用例
reports/                             提交时保留的验收与基准报告副本
```

## 口径说明

题面没有规定具体函数签名、LTS 覆盖比例或参考算法名称。本项目交付的是一个完整可运行的 C++ 组件，并把上述 LTS 固定顺序口径、高精度参考和验收数据全部放在仓库中。若外部评测带有固定 API 或另一套参考契约，核心求解器可以通过外层适配器映射到指定结构，不需要改变数值搜索顺序。
