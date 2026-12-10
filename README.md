# advbind：换片保持绑定的多 Worker 对抗训练

本项目从空仓库实现了一个可运行、可测试、可一键验收的对抗训练内核。它在 2、4、8 个真实执行单元上运行同一组样本，保证样本身份、扰动、原样本损失和参数轨迹不随分片边界或 worker 重排而改变。

当前验证环境为 Ubuntu 24.04、Python 3.12.3、PyTorch 2.15.0+CPU、16 个逻辑 CPU，且没有可用 NVIDIA GPU。依赖安装在 `/home/hj/.local/lib/python3.12/site-packages`，运行脚本会自动把该目录加入 `PYTHONPATH`。

## 一键验收

```bash
./run_checks.sh
```

该命令先运行 10 个单元/回归测试，然后启动完整验收器。也可以分开运行：

```bash
python3 -m unittest discover -s tests -v
python3 acceptance.py
```

验收结果写入：

- [artifacts/acceptance-report.json](artifacts/acceptance-report.json)
- [artifacts/reproducibility-report.json](artifacts/reproducibility-report.json)
- [artifacts/performance-report.json](artifacts/performance-report.json)

性能验收会进行 3 次独立配对测量以吸收共享 CPU 主机的调度抖动，门禁使用三次比值的中位数，原始每次结果都保留在 JSON 报告中。最近一次通过 `./run_checks.sh` 的完整验收耗时约 79 秒，退出码为 0。

## 实测闸门

### 跨拓扑和跨运行复现

验收使用 128 个样本、`16-32-4` float64 MLP、`epsilon=0.05`、6 个训练步，分别用 torchrun 启动 2、4、8 个 worker，并额外重复一次 W=8。

| 比较 | 最终参数最大绝对差 | 逐字段最坏最大绝对差 | 门槛 |
| --- | ---: | ---: | ---: |
| W=4 对 W=2 | `2.78e-17` | `2.22e-16` | `< 1e-7` |
| W=8 对 W=2 | `2.78e-17` | `4.44e-16` | `< 1e-7` |
| W=8 重复运行对 W=8 | `0.0` | `0.0` | `< 1e-7` |

所有步的绑定审计均为 `ok=true`。所有记录扰动的 `max|delta|` 与 `epsilon=0.05` 的最大误差为 `0.0`，没有通过减小扰动幅度换取复现或速度。

### 吞吐和内存

性能门使用固定的 CI 级拓扑负载，即 128 个样本、`8-16-4` float64 MLP、`epsilon=0.05`。每个 worker 数下分别启动普通训练和对抗训练 torchrun 组，连续完成 3 次配对尝试，每次包含 3 个预热步和 5 轮、每轮 10 个计时步；两次模式的启动顺序在尝试间交替。吞吐按 `完成样本数 / 计时步总秒数 * 3600` 计算，吞吐门使用 3 次比值的中位数，内存门使用 3 次中的最差 worker RSS 比。

| Worker 数 | 三次吞吐比 | 中位吞吐比 | 门槛 | 三次最差 RSS 比 | 门槛 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | `0.7995, 0.8798, 0.8601` | `0.860070` | `>= 0.75` | `1.003100` | `<= 1.15` |
| 4 | `0.7390, 0.9182, 0.8966` | `0.896566` | `>= 0.75` | `1.002100` | `<= 1.15` |
| 8 | `0.8144, 1.3302, 0.8539` | `0.853892` | `>= 0.75` | `1.003348` | `<= 1.15` |

三个 worker 数的中位吞吐比均通过，最差中位值为 W=8 的 `0.853892`，三次测量中的最差内存比为 `1.003348`。共享主机上的单次调度会造成明显波动，例如 W=4 的第一次尝试为 `0.7390`，W=8 的第二次尝试因普通模式变慢而出现 `1.3302`；验收器保留这些原始值，并用中位数判定稳态门槛。CPU 环境没有 CUDA，因此内存门使用每个 worker 的 `ru_maxrss` 高水位 RSS。Worker 代码保留了 `torch.cuda.max_memory_allocated()` 遥测路径；在有 GPU 的环境中可扩展为 CUDA 显存统计。

## 核心设计

### 1. 样本身份和分片计划

每个样本有全局整数 ID。`advbind/plan.py` 使用主种子、训练步和 SplitMix64 哈希生成与 worker 数无关的确定性排列，再把同一排列切成 2、4 或 8 个平衡分片。

改变 W 只改变分片边界，不改变同一训练步的规范排列。每个 `ShardPlan` 包含 `plan_id`、每个 rank 的样本 ID 和 `owner_map`。每一步都重新生成计划，因此 worker 换片是常规路径，不是特殊恢复分支。

### 2. 不依赖 worker 的扰动随机流

`advbind/identity.py` 的 `deterministic_signs(seed, generation_step, sample_ids, dim, domain)` 是 `(主种子, 步号, 样本 ID, 特征号, 域)` 的纯函数。它不读取 worker 本地 `torch.Generator`、Python 随机状态或其他 rank 的随机流。

梯度非零时，FGSM 方向直接取 `sign(grad_x)`。只有精确零梯度元素才使用上述身份反查符号补全，保证每个扰动分量仍为完整的 `±epsilon`。因此样本从 rank 0 移到 rank 7 后，其扰动方向和幅度不变。

### 3. 每步扰动和梯度累积

默认验收调度为 `reuse_fgsm`：

1. 第 0 步使用样本身份流生成完整 L-infinity 球内的确定性符号扰动。
2. 每个 worker 对当前分片计算原样本干净损失、对抗损失和输入梯度。
3. 对抗损失使用 `reduction="sum"`，在 microbatch 间累加参数梯度。
4. 同一次反向得到的输入梯度用于生成下一轮绑定扰动。
5. 所有 worker 的局部梯度和按固定 rank 顺序聚合，协调器只除以全局样本数 `N` 一次。
6. 每个长驻 worker 在每个任务开始时调用 `zero_grad(set_to_none=True)`，避免跨步骤残留梯度。

项目还提供严格同步骤 FGSM 模式 `same_step_fgsm`，即先对干净样本求输入梯度并生成本步扰动，再对对抗样本做前向和反向。单元测试覆盖该内核的扰动幅度和绑定行为。

梯度使用和式语义而不是 microbatch 均值后再平均，因此不均匀分片和尾片不会引入 mean-of-means 偏差。

### 4. 换片后的绑定与错配检测

分布式验收入口 `distributed_entry.py` 由 `torch.distributed.run` 启动。所有 rank 初始化 Gloo 进程组，并创建 `SharedBindingStore`。共享内存中包含按全局样本 ID 索引的扰动表、干净损失表、训练损失表，以及按 rank 索引的 RSS 和梯度行。

每个 worker 完成计算后，按 `sample_ids` 把结果写入规范槽位。barrier 后，所有 rank 看到同一份按样本 ID 排列的数据。梯度行按 rank 固定顺序求和，避免完成顺序或网络归约顺序影响结果。

`advbind/binding.py` 的 `verify_step_binding` 会检查：

- 返回样本集合是否恰好覆盖全部样本，是否有重复、缺失或额外 ID。
- 每个样本报告的 worker rank 是否等于分片计划的 owner。
- 返回行顺序是否与计划分片一致。
- 实际扰动与发送的绑定扰动是否逐元素一致。
- 扰动 SHA-256 摘要是否匹配。
- 扰动最大幅度是否等于配置的 `epsilon`。

任何不一致都会抛出 `BindingError` 并使验收失败。`tests/test_binding.py` 包含交换扰动、错误 owner 和降低幅度三类错配回归。

### 5. 执行后端

- `distributed_entry.py` 加 `advbind/distributed.py`：验收使用的真实多进程后端，torchrun 管理 2/4/8 个 worker，Gloo 用于启动和对象集合，共享内存用于低开销绑定表和梯度行聚合。
- `advbind/trainer.py` 的 `TrainingConfig(backend="process")`：`ProcessPoolExecutor` 加 fork worker 的协调器路径，返回带身份标签的结果并由父进程按 ID 归并。
- `backend="inline"`：单进程逻辑执行路径，用于快速单元测试和 oracle 对拍。

## 代码结构

```text
advbind/
  identity.py        # SplitMix64 身份随机流和张量摘要
  plan.py            # 与 W 无关的确定性换片计划
  binding.py         # owner/ID/扰动/幅度绑定审计
  model.py           # 确定性 float64 MLP 和固定数据集
  worker.py          # worker 任务、FGSM 扰动、microbatch 梯度累积
  shared_store.py    # 单机共享内存绑定表和梯度行
  distributed.py     # torchrun/Gloo 分布式步骤和性能模式
  trainer.py         # 进程池/inline 训练编排和 JSON 报告
  benchmark.py       # 进程内基准和门禁常量
  acceptance.py      # 2/4/8 全量验收编排
  cli.py             # python -m advbind 命令行
distributed_entry.py # torchrun 入口
acceptance.py        # 根验收脚本
tests/               # 10 个单元和回归测试
```

## 常用命令

运行单元测试：

```bash
PYTHONPATH=/home/hj/userfeedback2/uid5-0006:/home/hj/.local/lib/python3.12/site-packages \
python3 -m pytest tests -q
```

运行完整验收：

```bash
./run_acceptance.sh
```

手动启动 W=8 复现轨迹：

```bash
PYTHONPATH=/home/hj/userfeedback2/uid5-0006:/home/hj/.local/lib/python3.12/site-packages \
python3 -m torch.distributed.run \
  --nproc_per_node=8 --master_port=29501 \
  distributed_entry.py verify \
  --workers 8 --steps 6 --samples 128 \
  --input-dim 16 --hidden-dim 32 --classes 4 \
  --epsilon 0.05 --microbatch-size 32 \
  --output artifacts/manual-repro-w8.json
```

进程池 CLI 也提供单拓扑验证和基准：

```bash
python3 -m advbind verify --workers 8 --steps 6 --samples 128 --output /tmp/advbind.json
python3 -m advbind benchmark --workers 2,4,8 --output /tmp/advbind-bench.json
```

## 对题目禁止事项的落实

- 没有减小 `epsilon`：验收记录的幅度误差为 0，测试会拒绝减半扰动。
- 没有筛选困难样本：分片覆盖全部 ID，缺失或重复都会失败。
- 没有借用其他 worker 的随机流：扰动符号是样本身份和步号的纯函数。
- 没有按完成顺序拼接结果：所有输出按全局样本 ID 归位。
- 没有用干净数据成绩替代绑定正确性：验收首先检查绑定和轨迹复现，性能门独立判定。
- 样本与扰动错配时，绑定审计会直接抛出错误，而不是继续生成“漂亮”的训练指标。

## 验证边界

本仓库的自动验收面向当前 CPU 环境和固定小规模确定性 workload，用于严格验证拓扑无关的绑定、数值复现、梯度语义和系统开销。更大模型或 GPU 部署时，应使用 `distributed_entry.py benchmark-mode` 或 `python3 -m advbind benchmark` 重新测量 CUDA 显存和稳态吞吐；绑定协议和复现阈值不依赖具体模型规模。
