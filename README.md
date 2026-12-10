# batch-ot-allocator

确定性的批次最优传输分配器，面向不等大小样本集、缺失特征、重复代价、
代价并列和分块/分片求解。实现使用 Python、NumPy 和 SciPy HiGHS；热路径
按行块流式计算代价，只保留稀疏候选图和稀疏分配矩阵，不物化完整
`N × M` 代价矩阵。

一键验收：

```bash
python3 run_all_tests.py
# 或只运行独立闸门
python3 acceptance.py
# 单元测试
python3 -m pytest -q tests
# 演示
python3 examples/quickstart.py
```

验收报告写入 `artifacts/acceptance-report.json`，性能原始数据写入
`artifacts/benchmark-sharded.json`、`artifacts/benchmark-baseline.json` 和
`artifacts/benchmark-report.json`，内存数据写入 `artifacts/memory-report.json`
与 `artifacts/memory-gate.json`。

## 验收口径与本机实测

运行环境为 Ubuntu 24.04、Python 3.12.3、NumPy 2.5.5、SciPy 1.18.1，
AMD Ryzen 7 9700X / 16 逻辑核。最新 `python3 acceptance.py` 全部通过：

| 题目要求 | 实现与验证 | 实测 |
| --- | --- | --- |
| 行列总量与整批高精度参考一致，相对误差 `<1e-6` | 完整 float64 HiGHS LP 作为 oracle；随机不等大小用例比较行/列边际和稀疏计划 | 最大代价相对误差 `4.44e-16`，最大计划相对误差 `1.53e-16` |
| 匹配代价一致 | 同一 masked cost 定义下比较分片列生成目标与全批 LP | 验收随机用例最大 `4.44e-16`；性能负载代价差 `1.59e-11` |
| 两端梯度一致 | 按最优计划的包络定理解析求导，缺失坐标导数为 0；对照全批参考计划梯度和中心有限差分 | 最大梯度相对误差 `6.81e-17`；有限差分误差约 `3.5e-11` |
| 任意样本重排不改变匹配语义 | 可选稳定 `ids`；无 ID 时按确定性特征字节/掩码内容规范排序，求解后映射回原顺序 | 3 组随机置换计划映射最大绝对差 `2.01e-16`；重复代价 + ID 置换的 `(source,target,weight)` 边集合完全相同 |
| 吞吐 ≥ 逐对全连接方案的 1.6 倍 | 基线物化完整 `960×720` 代价并解完整 LP；优化路径使用 96 行代价块、32 近邻候选和稀疏列生成。每侧 1 次预热、3 次计时取中位数 | 基线中位 `2701.21 ms`，分片中位 `591.64 ms`，加速 **`4.57×`**；较早一轮手动基准曾达 `6.15×` |
| 资源峰值 < 完整代价矩阵的 40% | 代价内核同时存活的块缓冲为 `block_rows × M × 25` 字节；基准块 96 行 | 完整代价矩阵 `5,529,600 B`，块工作缓冲 `1,728,000 B`，比例 **`0.3125`** |
| 多轮交换/列生成可稳定收敛 | 每轮稀疏 LP 后全局块扫描对偶约化代价，加入最违反边；证书为所有块 `C-U-V ≥ -tol` | 性能负载 4 轮收敛，最终 `min_reduced_cost ≈ -1.1e-16` |
| 不丢尾部样本、不重复计权、不用近似掩盖碰撞 | 所有正边际进入 Northwest 可行基；返回 CSR 稀疏计划并核对全部行/列和；列生成是精确 LP 证书而非近似匹配 | 24/19、48/37、73/51 和 `3×4` 全缺失等用例均守恒；支持边数不超过 `N+M-1` |

`tracemalloc` 还记录了包含候选图、Python 对象和 SciPy/HiGHS 分配的总
跟踪峰值 `21,054,522 B`，进程 `ru_maxrss` 约 `157.6 MB`。这两个数字包含
Python/NumPy/SciPy 运行时，不等同于题目所指的“完整代价矩阵”工作内存；
内存闸门使用可由代码结构直接核算的分块代价工作集。更大的
`2048×1536×64` 负载中，96 行块缓冲比例降至 `0.146`。

## 数学语义

给定源样本特征 `X∈R^{N×D}`、目标样本特征 `Y∈R^{M×D}`，布尔掩码
`M^X`、`M^Y` 表示观测坐标。默认代价是共同观测坐标上的均方误差：

```text
K_ij   = Σ_d M^X_id M^Y_jd
C_ij  = (1/K_ij) Σ_d M^X_id M^Y_jd (X_id - Y_jd)^2,  K_ij > 0
```

`K_ij=0` 的点对使用显式有限 `no_overlap_cost`，不会被删除。也可以设置
`normalize_common_cost=False` 使用共同坐标平方和。缺失值可以直接传
`NaN`，此时掩码自动按非 NaN 生成；显式掩码优先。

边际质量 `a∈R_+^N`、`b∈R_+^M` 描述每个样本的权重。默认
`normalize_marginals=True` 将两侧分别归一化为总质量 1，因此 `N≠M` 的
等权样本集自然对应 `a_i=1/N`、`b_j=1/M`。若调用方提供总质量相等的原始
权重并设置 `normalize_marginals=False`，求解器按原始质量返回计划。

分配问题为：

```text
min   Σ_ij P_ij C_ij
s.t.  Σ_j P_ij = a_i
      Σ_i P_ij = b_j
      P_ij ≥ 0
```

返回的 `plan` 是 `scipy.sparse.csr_matrix`。运输 LP 的基本解至多有
`N+M-1` 个正边，因此结果只保存匹配支撑，不保存稠密矩阵。

最优值对端点特征的梯度由包络定理给出：

```text
∂L/∂X_id = Σ_j P_ij · ∂C_ij/∂X_id
∂L/∂Y_jd = Σ_i P_ij · ∂C_ij/∂Y_jd
```

对默认 masked mean 代价，共同坐标的导数系数为 `2P_ij/K_ij`；缺失坐标
梯度严格为 0。

## 分片精确求解

直接求解完整 LP 需要 `N×M` 个代价变量和完整代价矩阵。本实现采用有界
候选图上的列生成：

1. 用 Northwest-corner 构造始终可行的稀疏初始基。
2. 按 `block_rows` 流式计算代价块，同时为每行加入 `k_neighbors` 个最近
   列。
3. 在候选边集合上建立稀疏等式约束矩阵，用 HiGHS 求运输 LP 和对偶
   `U_i,V_j`。
4. 再次流式扫描所有代价块，计算约化代价
   `R_ij=C_ij-U_i-V_j`。
5. 将最负的一批边加入候选图并重新求解，直到不存在超过数值容差的负
   约化代价。
6. 最终候选 LP 的解对完整问题最优，因为所有未入图边都满足对偶可行
   条件。

候选图通常只有 `O(kN + rounds·add_budget)` 条边；代价块和对偶扫描都
不保留完整矩阵。重复代价不会被去重合并成错误权重，每条样本和每条边
仍由其规范坐标/稳定 ID 标识。

## 快速使用

```python
import numpy as np
from batch_ot import allocate_features

rng = np.random.default_rng(0)
x = rng.normal(size=(128, 16))
y = rng.normal(size=(96, 16))
mask_x = rng.random((128, 16)) > 0.15
mask_y = rng.random((96, 16)) > 0.15

result = allocate_features(
    x,
    y,
    mask_x=mask_x,
    mask_y=mask_y,
    block_rows=32,
    k_neighbors=32,
    ids_a=[f"query-{i}" for i in range(128)],
    ids_b=[f"slot-{j}" for j in range(96)],
)

print(result.cost)
print(result.row_totals.sum(), result.col_totals.sum())
print(result.plan)                 # CSR allocation matrix
print(result.edge_table()[:10])   # [source, target, weight]
print(result.grad_x.shape, result.grad_y.shape)
```

也可以直接传入已有代价矩阵或自定义流式提供者：

```python
from batch_ot import allocate

result = allocate(cost=cost_matrix, weights_a=a, weights_b=b)

class MyCostProvider:
    n, m = 1024, 768
    def block_cost(self, i0, i1):
        # Return an (i1-i0, m) float64 block from storage/network/shards.
        ...

result = allocate(provider=MyCostProvider())
```

`AllocationResult.to_dict()` 可序列化为 JSON；`dense()` 仅在需要外部
稠密矩阵接口时调用。

## 命令与基准

```bash
python3 -m batch_ot.benchmark --mode sharded --iters 3 --warmup 1
python3 -m batch_ot.benchmark --mode baseline --iters 3 --warmup 1
python3 -m batch_ot.benchmark --mode sharded --memory --n-a 2048 --n-b 1536 --d 64
bash scripts/run_checks.sh
```

性能基线是同一工作负载上的“逐对全连接”路径：计算完整 float64 代价矩阵，
构造完整 `N×M` 运输 LP 并由 HiGHS 求解。计时包含代价生成和求解；基准子进程
不启用 `tracemalloc`，避免插桩扭曲吞吐。

## 仓库结构

```text
batch_ot/
  __init__.py      # 公开 API
  api.py           # 参数规范化、稳定排序、结果映射、梯度调度
  costs.py         # 数组/重排/缺失特征分块代价提供者
  cg.py            # 稀疏候选图列生成运输求解器与对偶证书
  gradients.py     # masked squared cost 的两端解析梯度
  reference.py     # 全批 HiGHS LP 与 Hungarian 高精度 oracle/基线
  benchmark.py     # 吞吐、内存和 JSON 报告
  cli.py           # batch-ot 命令入口
tests/test_batch_ot.py
examples/quickstart.py
acceptance.py
run_all_tests.py
scripts/run_checks.sh
pyproject.toml
artifacts/         # 验收、测试日志、基准和内存 JSON
```

## 依赖

- Python `>=3.10`
- NumPy `>=1.24`
- SciPy `>=1.10`
- 测试可选 pytest

本仓库不包含近似 Sinkhorn 或量化匹配路径。列生成的停止条件是全局约化
代价证书；随机测试和验收均与独立全批 float64 参考逐项对拍。
