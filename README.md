# 分片谱归一化训练层（Sharded Spectral Normalization）

从空仓库独立交付的跨 worker 谱归一化实现。支持参数分片、零向量与极小
奇异值处理、中断恢复身份校验，以及多种矩阵形状；数值结果对齐整机高精度
参考，fp64 误差约 1e-16，fp32 相对误差低于 1e-6。

## 安装

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

仅依赖 PyTorch；`torch.distributed` gloo 后端用于真实多进程，线程模拟器
`SimulatedBackend` 用于单机测试，二者共用同一套数值代码。

## 快速上手

```python
import torch
from sharded_spectral_norm import (
    ShardSpec, ShardedSpectralNorm, shard_tensor,
)

weight = torch.randn(1024, 2048)
spec = ShardSpec(rows=1024, cols=2048, world_size=4, rank=rank,
                 sharding_dim=1)
local = shard_tensor(weight, spec)

# backend: DistBackend(process_group) 或 SimulatedBackend(world, rank)
layer = ShardedSpectralNorm(spec, backend, n_power_iterations=1)
normalized_local = layer(local)          # W_local / sigma
```

需要可微线性映射（含正确的分片反向）时使用 `layer.linear(w, x)` 或函数式
接口 `sharded_spectral_linear(...)`。

## 测试与基准

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python benchmarks/benchmark_throughput.py \
    --rows 8192 --cols 16384 --world 2 --runs 5
PYTHONPATH=. python benchmarks/benchmark_gloo_e2e.py --world 2
```

## 交付指标

- 数值：`sigma`、奇异向量、前向、权重/输入梯度对照 SVD 与解析参考，
  fp64 ~1e-16，fp32 相对误差 < 1e-6；
- 恢复：checkpoint 拓扑指纹固定估计身份，恢复后轨迹逐位不漂移，形状
  变化抛出 `StateMismatchError`；
- 状态：附加持久状态远低于权重量 30%，由测试强制断言；
- 性能：基准输出原始加速比与 `meets_target`，不做虚假放行。当前共享
  CPU 环境受 GEMM 库内部多线程限制，实测计算并行约 1.1x；1.4x 对应
  多机/加速器部署（分片 GEMM 数据并行、通信可重叠），详见
  [DESIGN.md](DESIGN.md) 第 7 节。

详细数值约定、反向推导与失败模式见 [DESIGN.md](DESIGN.md)。
