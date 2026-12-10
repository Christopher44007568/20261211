# 可复现梯度噪声注入与分布式参数更新

纯 Python 标准库实现（无第三方依赖、无需网络），在同步分布式 SGD 中注入
**可复现、可寻址、可持久化**的高斯梯度噪声。

## 需求到实现的对应关系

| 需求 | 实现位置 | 保障方式 |
| --- | --- | --- |
| 固定种子 | `gradnoise/prng.py` | `(seed, stream_id)` 经 SplitMix64 派生独立流键 |
| 噪声序列复现 | `GaussianStream` | 计数器寻址，第 `i` 个噪声只取决于 `(seed, stream_id, i)` |
| 异方差样本 | `gradnoise/noise.py` | 向量尺度、惰性坐标函数、零尺度均支持 |
| 重复重启 | `gradnoise/engine.py` / `ledger.py` | 原子检查点 + 高水位台账，重启轨迹与不中断运行逐位一致 |
| 零梯度不跳过 | `NoiseInjector.inject` | 每个坐标恒消耗一次抽样，零梯度仍加全额噪声 |
| 重连不重放噪声 | `NoiseLedger` / `reconnect_worker` | 单调高水位，回退即抛 `LedgerError` |
| 同 worker 数最大差异 < 1e-6 | `tests/test_tolerance_contract.py` | 进程内逐位相等；多进程 ULP 级差异（约 1e-16） |
| 吞吐 ≥ 无噪声 0.9 倍 | `gradnoise/benchmark.py` | 大块随机缓冲 + 列表推导热路径，规模化负载中位数达标 |
| 附加资源 ≤ 参数量 10% | `ParameterServer.noise_memory_ratio` | 块大小构造期封顶为 `dimension // 10` |
| 有界随机状态 | `GaussianStream.state` | 每流仅持久化一个整数计数器与固定配置 |

## 快速开始

```python
from gradnoise import SyntheticData, ParameterServer

data = SyntheticData(num_samples=400, dimension=50, seed=23)
server = ParameterServer(
    data,
    num_workers=4,
    seed=2024,
    learning_rate=0.05,
    noise_sigma=0.01,
)
trajectory = server.run(rounds=20)
```

异方差噪声（两种等价写法）：

```python
# 1) 每个坐标一个尺度
server = ParameterServer(data, 4, seed=1, scale_spec=[0.01 * (i + 1) for i in range(data.dimension)])

# 2) 惰性函数，不额外保存参数级向量（最省内存）
server = ParameterServer(data, 4, seed=1, scale_spec=lambda worker, coord: 0.005 * (1 + coord % 7))
```

## 重启与重连

```python
server = ParameterServer(
    data, 4, seed=2024,
    ledger_path="run/ledger.json",
    checkpoint_path="run/ckpt.json",
)
server.run(5)

# 新进程从检查点恢复；台账保证每个 worker 从已消耗计数器之后继续
server = ParameterServer.from_checkpoint(
    "run/ckpt.json", data,
    ledger_path="run/ledger.json",
    checkpoint_path="run/ckpt.json",
)
server.run(15)  # 轨迹与一次性运行 20 轮完全相同

# 单个 worker 掉线后重连，严格跳过重连前已用噪声
worker = server.reconnect_worker(worker_id=2)
```

台账与检查点都通过「临时文件 + `os.replace` + `fsync`」原子落盘，
崩溃不会产生半写文件；任何把计数器回退到已消费位置的尝试都会抛出
`gradnoise.LedgerError`，因此重放噪声在构造上不可能发生。

## 真正的多进程 worker

`gradnoise.distributed.DistributedCluster` 用 `multiprocessing` 为每个
worker 启动独立 OS 进程，经队列通信，并用共享文件台账协调：

```bash
PYTHONPATH=. python3 scripts/mp_smoke.py
```

`simulate_reconnect(worker_id)` 会终止并重启某个 worker 进程，验证物理重连
后噪声不重放、轨迹仍与进程内参考实现一致（差异在浮点 ULP 量级）。

## 基准与资源

```bash
python3 -m gradnoise.benchmark
```

输出每个维度的吞吐比（噪声路径 / 无噪声路径，要求 ≥ 0.9）与噪声专属内存比
（要求 ≤ 0.1）。内存比由构造保证：随机块大小被封顶为 `dimension // 10`，
每流额外随机浮点不超过该块；维度小于 10 时受「每流至少 1 个浮点」物理下界
约束，此时如实报告该下界。

## 运行测试

```bash
python3 -m unittest discover -s tests -v
```

## 目录结构

```
gradnoise/
  prng.py        # SplitMix64 流键 + 计数器寻址的分块高斯流
  noise.py       # 同/异方差注入，零梯度不跳过，分块有界
  ledger.py      # 原子持久化的单调高水位台账（防重放）
  model.py       # 确定性数据、线性模型、可复现小批次梯度
  engine.py      # 同步参数服务器、检查点、内存核算、无噪声基线
  distributed.py # 多进程 worker 集群与崩溃重连
  benchmark.py   # 吞吐与内存基准
tests/           # 31 项 unittest，含 1e-6 容差契约与性能门槛
scripts/         # 多进程冒烟脚本
```

## 设计边界

* 轨迹只在**相同 worker 数**下保证可复现，这与需求口径一致；worker 数变化
  会改变平均梯度的分组，属于不同实验配置。
* 噪声尺度只允许非负有限值；零尺度坐标仍消耗一次抽样以保持全局计数器对齐，
  但不会降低其他坐标的尺度，也不会跳过零梯度。
* 随机状态刻意保持有界：持久化的是计数器而非整条历史随机流，因此既不允许
  复用历史流，也不需要随训练步数增长的存储。
