# 加权经验似然区间估计器（C++17）

本项目在空仓库中交付一个独立的 C++17 经验似然（Empirical Likelihood）均值区间估计器，并提供 C ABI、CSV CLI、原生回归测试、Decimal 高精度参考和延迟/内存基准。

## 数学口径

设有效观测为 \((x_i,w_i)\)。缺失记录、非有限值和负权重按明确状态处理；权重为 0 的记录不参与约束。默认计算置信水平 95%，卡方一自由度临界值为

\[
c_{0.95}=\chi^2_{1,0.95}=3.841458820694124\ldots
\]

对候选中心 \(\mu\)，令 \(g_i(\mu)=x_i-\mu\)。加权经验似然的拉格朗日乘子 \(\lambda\) 满足

\[
F(\lambda;\mu)=\sum_i \frac{w_i g_i(\mu)}
{1+\lambda g_i(\mu)}=0,
\qquad 1+\lambda g_i(\mu)>0.
\]

对应的剖面对数似然统计量为

\[
W(\mu)=2\sum_i w_i\log\!\left(1+\lambda g_i(\mu)\right).
\]

区间端点是方程 \(W(\mu)=c_{0.95}\) 在加权支撑 \([\min x_i,\max x_i]\) 内的左右根。求解器使用无量纲括号坐标、带括号保护的 Newton 迭代和二分回退；端点使用括号搜索与二分精化。实现不放宽矩约束，不把区间强制对称，也不截断或删除极端观测。

零方差样本、单条有效记录或所有有效观测相同会返回 `degenerate_constant`，端点与中心同为该常数值。空输入、无正权重、非法参数、非有限观测或迭代不收敛分别返回独立状态和 `converged=false`。每次 `el::estimate` 都创建局部求解状态，不保存上一个样本的 \(\lambda\) 或端点；批量接口中的失败样本不会污染后续样本。

仿射单调变换 \(y=a+bx\) 保持剖面统计量不变。\(b>0\) 时端点按 \(a+bL,a+bU\) 映射；\(b<0\) 时左右端点交换。非线性严格单调变换由 Decimal oracle 逐用例核对变换后的独立求解结果。

## 构建与验证

```bash
make all
make test
python3 tests/acceptance.py
make bench
```

`tests/acceptance.py` 会构建共享库和测试，运行原生断言，通过 ctypes 调用 C ABI，并与 `reference/high_precision_reference.py` 的 70 位 Decimal 求解结果比较。报告写入 `artifacts/acceptance-report.json`，基准写入 `artifacts/benchmark-report.json`。

当前环境中的一次完整结果为：

- C++ 原生测试：1273 项断言全部通过。
- 高精度 parity：92 个固定/随机/边界用例全部通过。
- 最大相对中心误差为 0；最大相对端点误差低于 `6e-16`；最大相对 λ 误差低于 `2e-16`。
- 基准负载：300 个样本，每个样本 `n=2000`，20 次预热。
- 延迟 p50：约 `17.60 ms`，p95：约 `19.26 ms`，p99：约 `19.76 ms`，门槛为 p95 `< 80 ms`。
- AddressSanitizer 与 UndefinedBehaviorSanitizer 下的 1273 项断言和 CLI 示例均通过。
- 在 `n=500000` 的内存探针中，值与权重输入状态为 8.0 MB，内核 `VmHWM` 峰值约 11.0 MB，RSS/输入状态约 `1.41`；核心迭代只使用常数个标量累加器，不分配随 N 增长的工作数组。验收器把该真实峰值比值不超过 2.0 作为内存门禁。

这些数值来自当前容器和编译选项；重新运行 `python3 tests/acceptance.py` 会生成新的报告。

## C++ API

```cpp
#include "el/empirical_likelihood.hpp"

std::vector<double> values = {0.0, 1.0, 2.0, 3.0};
el::Options options;  // 默认 95%
el::Result result = el::estimate(values);

if (result.converged) {
    // result.center, result.lower, result.upper
    // result.lambda_lower/upper, result.statistic_lower/upper
}
```

也可以传入权重和缺失掩码：

```cpp
const double weights[] = {1.0, 1.0, 2.0, 1.0};
const std::uint8_t observed[] = {1, 1, 1, 1};
el::Result result = el::estimate(
    values.data(), values.size(), weights, observed);
```

C ABI 见 [c_api.h](include/el/c_api.h)，实现入口见 [el_abi.cpp](src/el_abi.cpp)。Python/其他 FFI 可链接 `build/libel_interval.so` 并使用 `ElOptionsC`/`ElResultC`。

## 命令行

```bash
./build/el_cli --demo
./build/el_cli --csv examples/sample.csv --confidence 0.95
```

CSV 支持 `value`/`x`、`weight`/`w`、`observed`/`mask` 列。空值或 `NaN` 数值按缺失处理，`observed=0` 也表示缺失。

## 目录

- `include/el/empirical_likelihood.hpp`：C++17 核心求解器和结果类型。
- `include/el/c_api.h`、`src/el_abi.cpp`：稳定 C ABI。
- `src/el_cli.cpp`：CSV/演示 CLI。
- `bench/el_bench.cpp`：延迟分位数和 RSS 基准。
- `tests/test_el.cpp`：原生边界、不变量和随机属性测试。
- `tests/acceptance.py`：构建、C ABI、Decimal parity 和性能验收。
- `reference/high_precision_reference.py`：独立高精度参考求解器。
- `scripts/run_checks.sh`：一键检查入口。
