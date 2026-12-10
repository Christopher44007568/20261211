# 群体稳定性指标组件

组件位于 `include/psi/population_stability_index.hpp`，使用 C++20，无第三方运行时依赖。

## 构建和测试

```bash
make test
```

测试程序包含正确性检查和热路径微基准。微基准统计冻结模型上的分箱归属与计数更新，不包含一次性参考分箱构建。

## 核心语义

- 固定分箱使用 `FixedBins` 和参考 `DistributionAccumulator` 创建模型。
- 动态分箱使用 `QuantileBins` 和完整参考样本创建模型，分箱在模型构建时冻结。
- 多批次只合并固定长度的整数桶计数，不保存批次列表或批次样本。
- 动态分箱遇到重复边界值时使用冻结参考秩决定归属，`BoundarySide::Right` 取重复值第一个参考秩，`BoundarySide::Left` 取最后一个参考秩。
- 参考范围内没有可表示数值缝隙的空桶保留固定位置，并通过 `BinState` 明确标识。
- 每个桶报告原始参考计数、当前计数、实际占比、PSI 贡献和空桶状态。
- 空桶的实际占比保持为零，PSI 对数项使用 `0.0001` 的下限处理零值，参考和当前样本总数不被修改。
- 超出参考范围或非有限值不能写入动态模型，避免尾部样本被静默并入末端桶。

## 典型流程

```cpp
#include "psi/population_stability_index.hpp"

using psi::BoundarySide;
using psi::DistributionAccumulator;
using psi::PsiModel;
using psi::QuantileBins;

PsiModel model(QuantileBins(10, BoundarySide::Right), reference_samples);
DistributionAccumulator current = model.make_accumulator();

for (const auto& batch : batches) {
    DistributionAccumulator partial = model.make_accumulator();
    model.add_batch(partial, batch);
    model.merge_into(current, partial);
}

const psi::PsiReport report = model.evaluate(current);
```
