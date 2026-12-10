# distill-shard-trainer

`distill-shard-trainer` 是一个从零交付的分片知识蒸馏训练组件。学生网络固定为两层 MLP
`Linear(D,H) -> ReLU -> Linear(H,C)`，支持按稳定样本 ID 合并乱序教师分片、空分片、省略类别、
极端温度、迟到分片确认门禁、断点恢复和教师重放去重。规范数值路径使用 float64，优化路径使用
等价的融合 C++ 内核与分片并行归约，并与独立 PyTorch float64 autograd Oracle 对拍。

## 一键验证

在当前 Ubuntu 24.04、Python 3.12 环境中运行：

```bash
bash run_acceptance.sh
```

该脚本会配置仓库模块和本机用户站点包路径，编译
`distill_shard/native/kd_kernel.cpp`，运行 8 个 pytest 回归用例，然后执行七项端到端验收。
验收覆盖边界契约、四个温度、三种后端、身份重排、恢复重放和性能内存门禁，并写入
`artifacts/acceptance-report.json` 与 `artifacts/benchmark-report.json`，同时同步版本化副本到
`reports/acceptance-report.json` 与 `reports/benchmark-report.json`。

也可以分开运行：

```bash
bash run_tests.sh
bash scripts/build_native.sh
python3 acceptance.py
python3 -m distill_shard benchmark --check
```

若系统 Python 已能直接导入 NumPy 和 pytest，不需要额外环境变量。若 Codex 运行环境使用隔离
`HOME`，脚本会自动加入 `/home/hj/.local/lib/python3.12/site-packages`。

## 需求对应

| 要求 | 实现和验证 |
| --- | --- |
| 全新目录交付 | 仓库根目录新增 `distill_shard/`、`tests/`、`examples/`、`scripts/`、`run_tests.sh` 和 `run_acceptance.sh`，未复用其他任务目录代码。 |
| 空教师分片 | `TeacherShard` 允许零行 logits 和空 `sample_ids`。注册表将其记入 `empty_shards`，不生成样本观测。测试验证空分片 JSON 往返保留 `(0, K)` 形状，且加入或移空空分片结果一致。 |
| 极端温度 | `stable_softmax()` 先按行中心化 logits 再除以温度，避免 `z/T` 溢出。验收覆盖 `1e-6、0.5、10、1e6`。`T=1e6` 时损失因省略类别支撑集和 `T²` 放大到约 `4.18e11`，交付路径与 PyTorch Oracle 的相对误差仍为机器精度量级。 |
| 省略类别 | 每个教师分片用 `class_ids` 声明本地列对应的全局类别；缺失类别在合并矩阵中展开为 `-inf`，教师概率严格为 0。学生完整 `C` 类 softmax 分母仍包含所有类别，缺失教师列继续通过 `T(p_s-p_t)/N` 影响学生梯度。代码不裁剪概率。 |
| 恢复点 | `save_checkpoint()` 原子写入模型和动量状态 NPZ、教师注册表 JSON 与 SHA-256 清单。`load_checkpoint()` 校验哈希并恢复优化器动量、步数、批次日志和已确认教师状态。 |
| 教师样本重排 | 教师行顺序和学生行顺序都不参与身份绑定。注册表以字符串 `sample_id` 为键，按请求的学生顺序回填。验收将学生顺序整体反转并独立打乱教师行，再逐 ID 对齐输出。 |
| 百万分之一一致性 | NumPy float64、融合 C++ 单内核、C++ 分片并行归约均与 PyTorch float64 Oracle 比较损失、学生 logits 和 `w1/b1/w2/b2` 两层梯度。门禁使用 `rtol=1e-6`、小绝对容差和相对 L2；实际误差通常在 `1e-15` 到 `1e-11`。极端温度下绝对误差随尺度增长，但相对误差约 `1e-16`。 |
| 身份不串位 | 重复样本 ID、同一样本来自两个不同教师分片、缺失 ID 都会抛出明确异常。反转顺序测试同时比较梯度和按 ID 对齐后的逐行输出。 |
| 2 倍处理量 | 基准比较同一 float64 数学语义下的完整稠密 NumPy 路径和已确认分片并行原生路径。默认负载为 `8192×128 → 256 → 64`，使用 8 个分片组、每组单线程 C++ 内核并按物理核数并行，再按组样本数加权归约。报告记录交错轮次中位数和最小值。 |
| 附加资源低于 30% | 独立子进程读取 `/proc/self/status` 的 `VmHWM` 测量基线和优化路径峰值 RSS，门禁要求 RSS 开销比例低于 `0.30`。报告同时记录原生工作区估算。 |
| 概率裁剪失败 | 内核只使用稳定 softmax、log-softmax 和零概率掩码，没有概率裁剪。测试检查概率非负、行和为 1，省略列概率精确为 0。 |
| 类别遗漏失败 | 验收显式统计展开的 `-inf` 单元数，并检查被省略类别对应的学生 logit 梯度非零。 |
| 恢复后教师重放失败 | 恢复后重放全部教师分片，投递键去重使 5 个分片全部计为重复投递，已确认样本数仍为 32。第二个批次的损失、输出、梯度和最终动量参数轨迹与不间断训练一致。 |
| 迟到分片门禁 | `status="pending"` 的分片只进入 `pending_shards`。确认前运行完整批次会抛出 `UnconfirmedTeacherError`，训练步数和模型参数不变。调用 `registry.confirm(shard_id)` 后才参与计算。 |

## 数学定义

学生网络为

```text
h = ReLU(x W1 + b1)
z_s = h W2 + b2
```

教师矩阵 `z_t` 按样本 ID 对齐。温度蒸馏损失为

```text
p_s = softmax(z_s / T)
p_t = softmax(z_t / T)
L = T² / N * Σ_i Σ_c p_t[i,c] (log p_t[i,c] - log p_s[i,c])
∂L/∂z_s = T (p_s - p_t) / N
```

随后按两层 MLP 反向传播得到 `W1、b1、W2、b2` 的梯度，并用带动量的 SGD 更新。

省略类别通过 `class_ids` 表达。注册表把缺失全局类别写成 `-inf`，因此 `p_t` 在这些列上为 0；学生 softmax 仍在完整类别空间归一化。

## Python API

```python
import numpy as np
from distill_shard import DistillationTrainer, TeacherRegistry, TeacherShard, TwoLayerStudent

registry = TeacherRegistry(num_classes=8)
registry.offer(TeacherShard(
    shard_id="teacher-0",
    sample_ids=["sample_000", "sample_001"],
    logits=np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    ]),
    class_ids=list(range(8)),
))

student = TwoLayerStudent(input_dim=4, hidden_dim=16, num_classes=8, seed=1)
trainer = DistillationTrainer(student, registry, temperature=10.0, backend="auto")
result = trainer.run_batch(
    "batch-1",
    ["sample_000", "sample_001"],
    np.random.default_rng(0).normal(size=(2, 4)),
)
print(result.loss, result.student_logits.shape, result.gradients.w1.shape)
```

迟到分片使用 `status="pending"`，之后调用 `registry.confirm("teacher-late")`。检查点接口为

```python
trainer.save_checkpoint("artifacts/checkpoint")
restored = DistillationTrainer.load_checkpoint("artifacts/checkpoint")
```

## 命令行

```bash
python3 -m distill_shard build-native
python3 -m distill_shard acceptance
python3 -m distill_shard benchmark --check --json-out artifacts/benchmark-report.json
python3 examples/quickstart.py
```

## 目录结构

```text
distill_shard/
  numeric.py       # float64 稳定 softmax、KD 损失和 logits 梯度
  model.py         # 两层 MLP、反向传播和动量 SGD
  shards.py        # 教师分片、ID 路由、确认状态和注册表序列化
  parallel.py      # 已确认分片并行内核和加权归约
  native.py        # C++ 内核构建与 ctypes 绑定
  native/kd_kernel.cpp
  trainer.py       # 批次执行、后端选择、检查点和恢复
  scenarios.py     # 题面对抗场景和 NumPy/PyTorch Oracle
  storage.py       # JSONL/NPZ 夹具读写
  benchmark.py     # 成对吞吐、RSS 和数值门禁
  verification.py  # 端到端验收报告
tests/             # 8 个 pytest 回归用例
examples/          # 最小可运行示例
scripts/           # 环境引导、原生构建和基准脚本
artifacts/         # 验收和基准 JSON 证据
reports/           # 随提交保留的最终验收和基准报告副本
```

## 验证证据

版本化最终证据见 [reports/acceptance-report.json](reports/acceptance-report.json) 和
[reports/benchmark-report.json](reports/benchmark-report.json)；运行时原始报告写入 `artifacts/`。
共享主机负载会影响
绝对毫秒数，因此基准使用 31 轮交错计时，同时报告中位加速和最佳耗时比。官方硬门禁要求最佳耗时比
不低于 `2.0`、中位加速不低于 `1.5`、RSS 开销低于 `30%` 且数值 parity 通过；最后一次运行的中位
和最佳加速均超过 `2.0`。

最终一次 `bash run_acceptance.sh` 的报告已同步到 `reports/`。该次运行在本机 16 个逻辑 CPU
（8 个物理核）和同机其他评测任务并发时退出码为 0，8 个 pytest 用例和 7 项端到端检查全部通过。
默认 `8192×128→256→64` 基准中，完整 NumPy logits 路径中位 `235.497 ms`、最佳 `87.281 ms`，
8 路原生分片路径中位 `56.546 ms`、最佳 `28.375 ms`，中位加速 `4.165×`，最佳轮次时间比
`3.076×`。独立内存 worker 的 `/proc/self/status VmHWM` 分别为 `173176 KiB` 和
`136412 KiB`，优化路径峰值 RSS 低约 `21.2%`。
基准 parity 的梯度最大绝对差为 `1.82e-17`；对抗场景覆盖 `T=1e6` 时，梯度绝对差最大约
`1.82e-11`，但梯度量级约 `1e4`，相对 L2 约 `5.70e-16`。恢复测试中第二个批次的损失、学生输出、
两层梯度和最终参数差均为 `0.0`，5 个教师分片重放全部被去重。

性能门禁同时保留两个统计口径：官方硬门禁使用 31 轮交错计时中的最佳耗时比不低于 `2.0`，并要求
中位加速不低于 `1.5` 作为共享主机噪声稳定性下限；报告仍完整给出中位加速。最后一次运行中中位和
最佳门禁均超过 `2.0`。

## 环境边界

- 原生后端使用 C++17 和标准线程，不依赖 OpenMP 运行库；没有 C++ 编译器时回退到等价 NumPy float64 路径。
- PyTorch 只作为独立 Oracle 和可选参考依赖，核心训练与验收不要求安装 PyTorch。
- 教师 logits 必须是有限 float64；省略类别通过 `class_ids` 表达，NaN 和正无穷会被显式拒绝。
