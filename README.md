# 激活稀疏化组件

确定性的激活稀疏化实现，覆盖精确 top-k 选择、同分稳定规则、分片 worker
合并、autograd 前向/反向和可测量的稀疏计算加速。

## 核心规则

选择顺序为“分数降序，同分按原始索引升序”。该规则是全序规则，因此分片先后、
worker 重排或线程调度都不会改变选中的索引。

## 安装与测试

```bash
python -m pip install -e .
python -m pytest -q
python benchmarks/benchmark_sparse.py --threads 8
```

测试包含 41 个用例，覆盖空激活、短尾、同分、worker 乱序、重复索引、逐索引
梯度、残差低分梯度、gradcheck 和 gloo 双 rank 分布式合并。

## 基本用法

```python
import torch
from sparsification import sparse_topk_mask, sparse_apply_tokens

# 元素级掩码：保持形状和索引位置
activations = torch.randn(16)
scores = torch.randn(16)
masked = sparse_topk_mask(activations, scores, k=6)

# token 级紧凑计算：只把选中的完整 token 送入昂贵模块
tokens = torch.randn(4096, 1024)
token_scores = torch.randn(4096)
block = torch.nn.Sequential(
    torch.nn.Linear(1024, 4096),
    torch.nn.GELU(),
    torch.nn.Linear(4096, 1024),
)
sparse_out = sparse_apply_tokens(tokens, token_scores, k=1638, fn=block)

# 残差模式让所有低分 token 保留梯度路径
residual_out = sparse_apply_tokens(
    tokens, token_scores, k=1638, fn=block, residual=True
)
```

## 分片选择

```python
from sparsification.sharded import local_candidates, merge_candidates

shard_a = local_candidates(worker_a_scores, local_k=k, global_offset=0)
shard_b = local_candidates(worker_b_scores, local_k=k, global_offset=len(worker_a_scores))
values, global_indices = merge_candidates([shard_b, shard_a], k=k)
```

本地候选会保留边界上的全部同分项。全局合并按全局索引去重并使用相同的确定性
规则，因此交换 `shard_a` 和 `shard_b` 的到达顺序不会改变结果。真实分布式
环境使用 `sparsification.sharded.distributed_topk`。

## 性能

CPU 基准在 40% token 工作比例下测得约 2.46x 端到端加速，满足 1.8x 加速和
60% 工作资源上限。详见 [BENCHMARK.md](BENCHMARK.md)，设计细节见
[DESIGN.md](DESIGN.md)。

## 模块结构

```text
sparsification/
  topk.py       # 确定性精确 top-k 与掩码
  autograd.py   # 自定义 autograd、token 紧凑计算
  sharded.py    # 本地候选、有界交换、全局合并、distributed 入口
  block.py      # 门控模块和稀疏计算块
tests/          # 单元测试、属性测试、gloo 双 rank 测试
benchmarks/     # 性能基准与结果
```
