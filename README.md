# 批量 4×4 行列式

头文件库 `include/batch_det4.hpp` 对任意规模的 4×4 双精度矩阵批次计算行列式。
常规矩阵走长双精度部分主元消元；动态范围过大、接近退化或消元结果不可靠时，
自动切换到**精确二进制有理数回退**。回退不会把微小主元当成零，奇异矩阵仍返回
成功状态和精确值 `0`。

## 构建与验证

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bd4_benchmark 1048576 4
```

基准在当前 20 核环境实测约 `14x-16x` 逐项调用，scratch 比例约 `0.00055`。
基准自身会在低于 `6x` 或 scratch 比例不低于 `20%` 时以非零状态退出。

## C++ API

输入是连续的 `double`，每个矩阵 16 个元素。默认行主序；也可用列主序。输入只读。

```cpp
#include "batch_det4.hpp"

std::vector<double> matrices = load_matrices();  // count * 16
std::vector<bd4::Result> results(matrices.size() / 16);

bd4::BatchDeterminant engine;
engine.process(matrices.data(), results.size(), results.data(),
               bd4::MatrixLayout::row_major);

for (const bd4::Result& result : results) {
  if (result.ok()) {
    use(result.value);  // long double；奇异矩阵同样是 ok 且 value == 0
  } else {
    handle_non_finite(result.error_index);
  }
}
```

`determinant_single(matrix)` 用于单项计算；`determinant_batch(...)` 是便捷封装。
`BatchDeterminant` 可复用线程池，连续处理不同批尺寸而不改变任何状态。

### 状态

- `Status::ok`：计算完成。奇异、零行、重复行、接近退化都属于正常结果。
- `Status::non_finite_input`：16 个输入值中至少一个为 NaN/Inf；`value` 为 NaN，
  `error_index` 是输入存储中的首个非有限元素下标。该错误只影响本矩阵。
- 没有 `Degenerate`、`NearZero` 之类的错误状态，也不使用固定阈值把结果清零。

## 数值策略

1. 快速路径使用 80-bit `long double` 部分主元消元，并根据行绝对值和与消元主元
   相对尺度估计误差上界。
2. 若主元相对矩阵尺度过小、误差上界超过目标、结果为非有限，或零主元无法在快速
   精度下确认，转入精确回退。
3. 精确回退把每个有限 `double` 拆成 `尾数 × 2^指数`，把 4×4 行列式的 24 个排列项
   累加到定长大整数中，再做一次正确舍入。该过程对输入 `double` 的二进制值是精确的，
   因此零行、精确奇异、转置和极端动态范围不会因阈值截断而误判。

返回值是 `long double`。当 `|det| <= 8e9` 时，80-bit 结果的离散间隔小于 `1e-9`，
精确回退保证与高精度标量参考的绝对误差低于 `1e-9`。更大的行列式本身已无法用
80-bit 返回值表达 `1e-9` 的绝对间隔；实现仍给出正确舍入的精确值，比较时应使用
相对误差（测试中对 `1e1200` 量级结果使用 `<1e-17` 相对误差）。

## 确定性、顺序与资源

- 每个矩阵只写入自己的 `results[index]`，线程数、分块和请求排列不参与结果归约。
- 同一输入重复调用得到逐位相同结果；没有跨批次缓存或可变数值状态。
- 输入缓冲区只用 `const double*` 读取，重复调用前后字节不变。
- 除输入和输出外，库只保留固定大小的每线程 scratch（大整数累加器、排列项和
  线程元数据），不创建 `O(n)` 临时矩阵或排序缓冲。
- 空批直接成功返回，不启动线程；不同批尺寸共用同一线程池。

## CLI

stdin 读取空白分隔的数值，每 16 个组成一个矩阵；stdout 按输入顺序输出：

```text
OK <determinant>
ERR NON_FINITE <input-index>
```

```bash
./build/bd4_cli < matrices.txt
./build/bd4_cli --column-major --threads 8 < matrices.txt
```

输入不足 16 或 token 无法解析时退出码为 `2`；矩阵级非有限输入是正常计算结果，
进程仍以 `0` 退出。
