# scalar_batch — C++ 标量多项式批量求值

本项目从空白工程交付一个无状态、可重复调用的 C++17 批量标量函数求值内核。它把“标量函数”明确为一元多项式

`P(x) = Σ c_k x^k`

并提供 C++ API、C ABI、纯 Python 标准库 ctypes 封装、原生边界测试、`Fraction` 高精度验收、Python 参考路径性能闸门和内存闸门。

## 系数排列契约

`scalar_batch::CoefficientOrder::AscendingPower` 表示普通升幂排列，`coefficients[k]` 是 `x^k` 的系数。例如 `[1, -2, 3]` 表示 `1 - 2x + 3x²`。

`scalar_batch::CoefficientOrder::DescendingPower` 表示逆序降幂排列，`coefficients[k]` 是 `x^(count-1-k)` 的系数。同一多项式的逆序缓冲为 `[3, -2, 1]`。

两种排列走相同的 Horner 递推顺序，测试要求同一组输入在两种排列下逐点位级一致。最高次项始终作为 Horner 初始值进入计算，循环边界不会漏掉最后一个系数。

## 偶数段与奇数段

显式奇偶段接口定义为

`P(x) = E(x²) + x · O(x²)`

其中 `even_coefficients[j]` 对应 `x^(2j)`，`odd_coefficients[j]` 对应 `x^(2j+1)`。两个参数是独立数据身份，内核按指数奇偶映射，不交换数组。

对于完整系数缓冲，降幂排列下缓冲区下标奇偶与指数奇偶的关系会随阶数奇偶变化。核心实现通过“缓冲区位置到指数”的显式映射处理这一点；C++ 测试覆盖阶数 0 到 18 的奇偶段交错、交换奇偶段后的不同结果，以及偶数阶和奇数阶逆序系数。

## 边界和确定性

- 空求值点列表合法，返回成功且不写输出。
- 空系数列表按零多项式处理，所有求值点输出 `0.0`。
- 支持 0 阶常数多项式和阶数 0 到 64 以上的随机/固定样例。
- 点数量覆盖 0、1、2、3、4、7、8、9、15、16、17、31、32、33、63、64、65、127、128、129、257 及 1000 等尾段长度。
- 输入包含 NaN 或 Inf 时不会中断同批其他点。NaN 点产生 NaN 和状态位；有限系数下的 `±∞` 按最高非零项的符号和指数奇偶给出确定的 `±∞`，并避免 `0 * Inf` 造成的伪 NaN。
- 系数中的 NaN/Inf 通过逐点状态位 `SCALAR_BATCH_POINT_NON_FINITE_COEFFICIENT` 报告；输出仍按确定的 IEEE 递推生成。
- 内核不保存跨调用状态、不使用随机数或缓存。相同输入连续调用 100 次以上保持位级一致。
- 系数和点指针均为 `const`，核心只读取原缓冲；测试和 Python 验收会比较调用前后的字节内容。
- 每个求值点都与 `Fraction(float)` 对同一 binary64 输入计算的精确多项式值比较，不使用平均误差掩盖单点错误。

## 目录

```text
include/scalar_batch.h        C++17 API
include/scalar_batch_c.h      C ABI 和状态位
src/scalar_batch.cpp          Horner/奇偶映射/非有限值内核
src/scalar_batch_c.cpp        C ABI 包装
tests/test_scalar_batch.cpp   58,515 项原生检查
python/scalar_batch/          ctypes 封装和纯 Python Horner 参考路径
benchmarks/benchmark_batch.py 8 倍 Python 参考路径性能闸门
benchmarks/memory_gate.py     Python/ctypes 进程内存比例闸门
bench/bench_scalar.cpp        原生吞吐与 RSS 探针
scripts/acceptance.py        Fraction 逐点高精度验收
examples/quickstart.py        最小调用示例
run_all.sh                    一键构建、测试、验收、性能和内存闸门
reports/                      本次可复现的 JSON 报告（随提交保留）
```

## 一键验证

环境需要 GCC/G++ 13 或兼容的 C++17 编译器、`make` 和 Python 3。Python 验收与基准只使用标准库和 ctypes，不依赖 NumPy。

```sh
./run_all.sh
```

也可以分步执行：

```sh
make test
python3 scripts/acceptance.py
python3 benchmarks/benchmark_batch.py --points 300000 --degree 16 --repeats 7
python3 benchmarks/memory_gate.py --points 8000000 --degree 32
make bench
./build/bench_scalar --points 2000000 --degree 16 --iterations 7 \
  --output reports/native-benchmark-report.json
python3 examples/quickstart.py
make sanitize
```

性能脚本要求 C++ 内核中位加速和包含封送开销的高层绑定中位加速均不低于 8 倍，且逐点误差低于 `1e-10`；任一条件失败或脚本异常都会返回非零。内存脚本按 `(peak RSS - 输入输出字节数) / 输入输出字节数` 计算额外内存比例，低于 `0.30` 才通过。

## Python 调用

```python
import sys
sys.path.insert(0, "python")

import scalar_batch as sb

# P(x) = 1 - 2x + 3x^2
values = sb.evaluate_polynomial(
    [1.0, -2.0, 3.0],
    [-1.0, 0.0, 1.0, 2.0],
    order="ascending",
)

# 同一多项式的逆序系数
reverse_values = sb.evaluate_polynomial(
    [3.0, -2.0, 1.0],
    [-1.0, 0.0, 1.0, 2.0],
    order="descending",
)

# P(x) = (2 + 3x^2) + x * (4 + 5x^3)
even_odd = sb.evaluate_even_odd(
    [2.0, 3.0],
    [4.0, 5.0],
    [2.0],
)
```

## C++ 调用

```cpp
#include "scalar_batch.h"

std::vector<double> coefficients{1.0, -2.0, 3.0};
std::vector<double> points{-1.0, 0.0, 1.0, 2.0};
std::vector<double> outputs(points.size());

auto status = scalar_batch::evaluate_polynomial_f64(
    coefficients.data(), coefficients.size(),
    scalar_batch::CoefficientOrder::AscendingPower,
    points.data(), points.size(), outputs.data());
```

C ABI 见 `include/scalar_batch_c.h`，Python 封装通过 `build/libscalar_batch.so` 调用该 ABI。

## 最近一次最终验证结果

在当前 Ubuntu 24.04、GCC 13.3、AMD Ryzen 7 9700X、16 线程环境中，`./run_all.sh` 最终复跑结果为：

| 闸门 | 结果 |
| --- | --- |
| 原生 C++ 测试 | 58,515 项检查，0 失败；`make sanitize` 的 ASan/UBSan 复跑也无报错 |
| 高精度验收 | 182 个用例、16,932 项检查通过；最大单点绝对误差 `9.55e-16` |
| Python 参考路径性能 | 300,000 点、16 阶、7 次重复；C++ 内核中位 `0.761 ms`，纯 Python Horner 中位 `88.613 ms`，内核中位加速 `116.39x`，要求为至少 `8x` |
| Python 高层绑定端到端 | 同一 workload 下包含列表转缓冲和输出分配，绑定中位 `3.529 ms`，相对 Python 参考中位加速 `25.11x` |
| 与 Python Horner 逐点误差 | 最大 `6.66e-16`，阈值 `1e-10` |
| Python/ctypes 内存闸门 | 8,000,000 点、32 阶；输入输出 `128,000,264` 字节，峰值 RSS `139,596 KiB`，扣除输入输出后的比例 `11.68%`，要求低于 `30%` |
| 原生 C++ 内存探针 | 2,000,000 点、16 阶；扣除输入输出后的 RSS 比例 `7.33%`，内核路径无每批堆分配 |

机器共享负载会使绝对耗时和加速比波动，但当前脚本使用多次重复的中位数和明确退出码判定。详细机器可读数据在 [reports/acceptance-report.json](reports/acceptance-report.json)、[reports/benchmark-report.json](reports/benchmark-report.json)、[reports/memory-report.json](reports/memory-report.json) 和 [reports/native-benchmark-report.json](reports/native-benchmark-report.json)。

## 实现要点

内核按系数阶段外循环、求值点内循环，使同一系数阶段的所有点彼此独立；使用 `std::fma` 和 `#pragma GCC ivdep`，在 `-O3 -march=native` 下由 GCC 生成 AVX2/AVX-512 FMA 向量化循环。核心只使用栈上循环状态和寄存器，不分配辅助数组，因此附加内存为 O(1)。

性能比较没有替换基线。Python 基线是 `python/scalar_batch/reference.py` 中逐点、逐系数的标准 Horner 路径，与 C++ 实现求解同一多项式、使用同一系数顺序和同一组确定性输入。基准同时记录零拷贝 `array`/ctypes 内核计时和包含 Python 列表转换、输出分配的高层绑定计时；两类加速都高于题面的 8 倍闸门。
