# gradient-penalty

从零实现的 Worker 安全 WGAN-GP 梯度惩罚训练项。包内同时提供向量化分块高阶求导快路径、逐样本逐步高阶求导基准、确定性插值身份、真实进程 worker 聚合、半精度参数提升和性能/资源门禁。

## 需求对照

| 题目硬要求 | 实现与验证 |
| --- | --- |
| 空批 | `gradient_penalty` 对 `(0,D)` 和 `(0,C,H,W)` 返回零惩罚、零输入梯度和零参数梯度，不调用模型。Worker 空分片返回空报告。 |
| 非连续输入 | 插值点使用 `detach()` 后开启梯度，保留转置或切片步长。测试比较 `strided_real` 与 `contiguous()` 后结果，误差为 0。 |
| 半精度参数 | `precision="auto"` 将 float16/bfloat16 参数临时提升到 float64 计算二阶导数，结束后恢复原参数存储。验收与按 fp16 数值提升构造的 float64 oracle 对拍，误差约 `1e-12`。 |
| 随机插值点 | `canonical_alpha(B, seed)` 按全局样本号生成规范系数。Worker 只索引同一 alpha 向量，不消费共享 RNG。 |
| 惩罚值和两次反向结果 | `GradientPenaltyResult` 返回 `penalty`、一阶 `input_gradients=dCritic/dz`、二阶 `parameter_gradients=dGP/dtheta`，以及范数和逐样本惩罚项。 |
| 相对误差低于 `1e-6` | float64 主验收最大误差通常为 `1e-12` 到 `1e-14`。65 项端到端检查全部通过。 |
| Worker 样本身份不交换 | 分片索引构成不重不漏的全局集合。结果按 `sample_ids` 写回规范位置，完成顺序不影响合并。覆盖 1/2/3/4/8 worker、连续和跨步分片以及真实 fork 进程池。 |
| 速度至少为逐步路径 1.6 倍 | 默认 128×64、两层 128 隐藏层、float64 负载下，本机多次验收测得约 `14.5x` 到 `21.2x`，门槛为 `1.6x`。 |
| 峰值资源低于完整计算图两倍 | 默认每块最多 32 个样本，块内完成一阶建图和二阶参数梯度累积后释放图。子进程 `VmHWM` 对比报告写入 JSON，门槛为 `<2.0`。 |
| 允许复用有界中间导数值 | 每块复用该块的一阶输入梯度计算范数和二阶梯度，不保存整个批次的高阶图。 |
| 不漏批尾 | `range(0,B,chunk)` 使用 `min(start+chunk,B)`。B=1,2,3,5,7,13,31,33 与多种 chunk 的组合均对拍。 |
| 不重复计惩罚 | 每个全局样本只属于一个 shard 和一个 chunk。分布式贡献使用全局 `B` 作分母，父进程按 id 合并。 |
| 不截断小梯度 | 实现没有梯度 clamp、范数下限或小梯度阈值。`1e-8` 末层缩放得到的约 `1e-9` 输入梯度保持非零并与基准一致。 |

## 快速开始

```python
import torch
from gradient_penalty import MLPCritic, gradient_penalty

torch.manual_seed(20261211)
critic = MLPCritic(input_dim=16, hidden_sizes=(64, 64)).double()
real = torch.randn(32, 16, dtype=torch.float64)
fake = torch.randn(32, 16, dtype=torch.float64)

result = gradient_penalty(
    critic,
    real,
    fake,
    seed=20261211,
    coefficient=10.0,
    target=1.0,
    chunk_size=8,
    precision=torch.float64,
)

print(float(result.penalty))
print(result.input_gradients.shape)
print([g.shape for g in result.parameter_gradients])
```

标准 WGAN-GP 通常使用 `coefficient=10.0`。默认 `coefficient=1.0` 便于直接核对数学定义。

也可以直接传入已经生成的插值点。

```python
interpolated = 0.5 * real + 0.5 * fake
result = gradient_penalty(critic, points=interpolated)
```

## 返回值

`GradientPenaltyResult` 包含以下字段。

| 字段 | 含义 |
| --- | --- |
| `penalty` | `coefficient * mean_i ((||g_i||_2 - target)^2)` 的标量值。 |
| `input_gradients` | 第一次反向得到的 `d critic(z_i) / d z_i`，形状与插值输入相同。 |
| `parameter_gradients` | 第二次反向得到的 GP 对 `model.parameters()` 的梯度列表。不影响 GP 的最终偏置会规范为零张量。 |
| `interpolation` | 规范顺序的插值点。 |
| `alpha` | 每个全局样本的插值系数。 |
| `sample_ids` | 规范全局样本编号 `0..B-1`。 |
| `gradient_norms` | 每个样本的一阶输入梯度 L2 范数。 |
| `penalty_terms` | 每个样本的未平均平方项。 |
| `worker_reports` | Worker 模式下的局部分片报告。 |

如果需要把梯度写入模型，使用 `apply_parameter_gradients(model.parameters(), result.parameter_gradients)`，或者使用 `GradientPenaltyTrainer`。

```python
from gradient_penalty import GradientPenaltyTrainer

trainer = GradientPenaltyTrainer(critic, coefficient=10.0, chunk_size=8)
result = trainer.step(real, fake, optimizer=optimizer)
```

## Worker 身份

```python
from gradient_penalty import run_worker_gradient_penalty

result = run_worker_gradient_penalty(
    critic,
    real,
    fake,
    workers=4,
    mode="strided",
    backend="process",
    seed=20261211,
    chunk_size=4,
)
```

`mode="contiguous"` 使用均衡连续区间，`mode="strided"` 使用 `rank, rank+workers, ...`。`backend="sequential"` 用于确定性逻辑分片，`backend="process"` 使用 fork 进程池，`backend="thread"` 提供线程池选项。

每个 worker 收到全局 id 对应的局部数据和 alpha 切片。返回结果携带 `sample_ids`。聚合时先校验所有 id 恰好构成完整集合，再按 id 写入合并张量。因此 worker 完成顺序或分片换序不会交换插值样本身份。

## 算法与性能路径

快路径按块执行以下步骤。

1. 生成或接收规范 alpha 和插值点。
2. 对一个块运行 critic，得到每个样本的标量分数。
3. 用 `torch.autograd.grad(..., create_graph=True)` 得到块内输入梯度。
4. 计算逐样本 L2 范数和惩罚项。
5. 用全局批次大小 `B` 作为分母计算块贡献，并立即对模型参数做第二次 `autograd.grad`。
6. 累加参数梯度和惩罚标量，保存 detach 的一阶梯度，然后释放当前块高阶图。

`stepwise_gradient_penalty` 是独立基准。它对每个样本单独执行一次带 `create_graph=True` 的一阶求导，再组合全部逐样本图执行一次参数二阶反向。性能门禁比较的是完整端到端调用中位数，而不是只比较某一个算子。

## 验证命令

```bash
./run_tests.sh
./run_acceptance.sh
python3 benchmarks/benchmark.py --check --output artifacts/benchmark-report.json
```

当前环境已安装 PyTorch 2.15 CPU、NumPy 和 pytest。若当前 shell 的 `HOME` 被隔离而看不到 `/home/hj/.local/lib/python3.12/site-packages`，脚本会自动把该用户站点目录加入 `PYTHONPATH`。也可以显式运行。

```bash
PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages python3 -m unittest discover -s tests -v
PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages python3 acceptance.py
```

验收产物包括。

- `artifacts/acceptance-report.json` 65 项检查和完整基准摘要。
- `artifacts/benchmark-report.json` 计时、误差、加速比和子进程 RSS 比值。
- `artifacts/unit-test.log` 单元测试输出。
- `artifacts/acceptance-run.log` 验收控制台输出。

性能数字会随机器并行负载变化。门禁始终由当次 JSON 中的中位时间和实测误差判定，失败时脚本返回非零退出码。

## 目录结构

```text
gradient_penalty/
  __init__.py          # 公共 API
  core.py              # 快路径、逐步基准、结果结构和梯度写回
  interpolation.py     # 确定性 alpha、插值和分片
  workers.py           # 逻辑/进程/线程 worker 与 id 归并
  trainer.py           # 训练项包装器
  models.py            # 示例 MLP critic
  precision.py         # 半精度参数临时提升和恢复
  benchmark.py         # 性能、误差和内存门禁
tests/test_gradient_penalty.py
benchmarks/benchmark.py
acceptance.py
examples/quickstart.py
```

Repository initialized for 20261211.
