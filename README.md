# 空间区域重合评分（多节点联合计算）

对软预测与区域目标计算逐区域重合分数（软 Dice）。多个节点各自持有数据的一个分片，
调用同一个函数即可通过一次 all-reduce 联合得到单份全局结果，且每个节点的局部梯度
与整机单次计算逐元素一致。

## 安装与运行

依赖 PyTorch（CPU 即可，无需 numpy）。

```bash
python3 -m pip install -e ".[test]"
python3 -m pytest tests/
python3 benchmarks/benchmark.py
```

## 接口

```python
from region_overlap import region_overlap_score

result = region_overlap_score(pred, target, num_regions=C, ignore_index=-100)
```

- `pred`：浮点张量，形状 `(C, *spatial)`，每个区域的软分数（如概率），可带梯度。
- `target`：整型张量，形状 `(*spatial,)`，每个像素的区域 id，`ignore_index` 表示不参与评测。
- 多节点使用时先 `torch.distributed.init_process_group(...)`，每个节点传入自己的分片，
  所有节点得到相同的全局结果；未初始化分布式时退化为单机计算。

`RegionOverlapResult` 字段：

| 字段 | 含义 |
| --- | --- |
| `score` | 标量聚合分数，按全局目标像素数加权 |
| `region_scores` | `(C,)` 逐区域 Dice 分数（float64） |
| `valid_counts` | `(C,)` 逐区域有效目标像素数（int64） |
| `total_valid` | 有效像素总数 |
| `local_scores` / `local_valid_counts` | 本节点分片单独的逐区域分数与计数 |
| `intersection` / `pred_sum` | 全局交集质量与预测质量（float64） |

## 评分定义

对每个区域 `c`，在有效像素上计算

```
dice_c = 2 * sum_p(pred[c, p] * [target[p] == c]) / (sum_p(pred[c, p]) + count_c)
```

- 分母严格使用**有效像素**的预测质量与目标计数，不用张量大小或常数替代。
- 分母恰为 0（无目标且预测全零）的区域按约定记 1 分。
- 聚合分数按全局目标计数加权：**零目标区域的权重恒为 0**，权重来自整数计数的
  all-reduce，与节点排序无关；全部无有效像素时退化为等权平均（确定性）。
- 只有几个像素的极小区域照常计入 `valid_counts` 与 `region_scores`，不会漏评。

## 设计要点

- **线性扫描**：分块 `gather + index_add` 求全部区域的交集与计数，预测质量以独立
  float64 小块累加；不做逐区域掩码循环，也不展开 one-hot。
- **精确性**：统计量以 float64 累加，计数用整数 bincount，分布式与单机结果仅差
  浮点归约顺序（约 1e-15）。
- **梯度对齐**：自定义 autograd all-reduce（前向求和、反向恒等），配合 gather/index_add
  的自动反向，使每个节点分片上的梯度与整机梯度在相同像素上逐元素一致。
- **内存**：临时缓冲区按输入字节数预算分块，峰值额外占用低于输入总大小的 0.3 倍。

## 验证

测试覆盖边界情形组合、手工算例、梯度对齐、忽略像素、分母正确性、2/3/4 节点
分布式一致性、节点重排不变性，以及所有节点结果一致。基准同时校验速度至少为
逐区域循环的 2 倍、峰值额外内存不超过输入大小的 0.3 倍。

本机 CPU 实测（`C=12`、`3,000,000` 像素）：向量化 131.0 ms，逐区域循环 516.9 ms，
加速 3.95x；`C=8`、`8,000,000` 像素时峰值额外内存 0.226x 输入大小。
