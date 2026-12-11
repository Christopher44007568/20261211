# 位矩阵转置（C++17，header-only）

把按位打包的 `height x width` 矩阵转置为 `width x height`，覆盖非方阵、
空矩阵、64 位尾字、透明填充、非紧凑步长、连续批次和极端尺寸。

## 接口

头文件：`include/bittranspose/bittranspose.hpp`

- `wordsForBits(bits)`：容纳指定位数所需的 64 位字数。
- `transpose(src, dst, height, width, srcStrideWords, dstStrideWords)`：
  显式步长版本。
- `transpose(src, dst, height, width)`：紧凑步长版本。
- `transposeBatch(src, dst, height, width, batchCount)`：连续批次版本，
  无成员间状态。

填充位不会被当作数据，目标尾字中的填充位保持原值；实现不做堆分配。

## 构建与验证

```bash
make test     # 正确性测试（零警告，逐位参考比对）
make bench    # 性能基准，低于 8 倍加速时失败
```

或使用 CMake：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

设计细节见 `docs/DESIGN.md`。
