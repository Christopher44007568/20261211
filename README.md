# hard-focus-training — 难例关注训练项

`hard-focus-training` 是零第三方运行时依赖的 Python 组件，用于计算多分类任务中带类别均衡的 focal 训练项、逐案例有效权重和逐类 logit 导数。组件同时提供 70 位 `Decimal` 集中式精确参考、float64 流式引擎和确定性验收基准。

当前环境为 Ubuntu 24.04、Python 3.12.3。运行 `bash run_all_tests.sh` 会执行编译检查、12 个单元测试和 816 项验收检查，报告写入 `artifacts/acceptance-report.json`。

## 快速开始

```bash
bash run_all_tests.sh
python3 examples/basic_usage.py
python3 -m hard_focus.benchmark --cases 120000 --classes 8 --repeats 5 --strict
python3 -m hard_focus.benchmark --json artifacts/benchmark-report.json
```

最小 API：

```python
from hard_focus import (
    FocusCase,
    FocusConfig,
    FocalTrainingEngine,
    centralized_reference,
)

cases = (
    FocusCase("head-easy", 0, (5.4, -3.0, 0.5, 0.0), sample_weight=1.0, node_id="node-2"),
    FocusCase("confident-wrong", 1, (-5.0, 1.0, 6.2, 0.0), node_id="node-0"),
    FocusCase("long-tail-only", 2, (2.0, 4.0, -5.0, 0.5), sample_weight=1.5),
)
config = FocusConfig()
engine = FocalTrainingEngine(config)

reference = centralized_reference(cases, class_count=4, config=config)
full = engine.evaluate(cases, class_count=4)
chunked = engine.evaluate_chunks(cases, class_count=4, chunk_sizes=[2, 1])
```

输入也支持字典，键名兼容 `case_id/id/example_id/sample_id`、`label/y/target/class_id`、`logits/scores/logit`、`sample_weight/weight/w` 和 `node_id/node/worker/shard`。

## 数学口径

对案例 \(i\)，设真实类别为 \(y_i\)，样本权重为 \(s_i\)，softmax 后真实类概率为

\[
p_i=P(y_i\mid x_i).
\]

类别 \(c\) 的唯一案例数为 \(n_c\)。有效样本数和类别因子为

\[
E_c=\frac{1-\beta^{n_c}}{1-\beta},\qquad \alpha_c=\frac{1}{E_c}.
\]

focal 困难度、有效案例权重和案例损失为

\[
h_i=(1-p_i)^\gamma,
\]

\[
v_i=s_i\alpha_{y_i}h_i,
\]

\[
\ell_i=v_i(-\log p_i).
\]

全局目标只使用一次集中式样本权重和：

\[
L=\frac{\sum_i \ell_i}{\sum_i s_i}.
\]

所有分片、尾批和节点重排都复用同一个 \(\sum_i s_i\)。引擎不会在批内再次除以局部权重和，因此切批和执行次序不会改变归一规模。零样本权重案例仍保留在身份、类别状态和导数零贡献中，总样本权重为零时目标和导数均为零。

逐案例 logit 导数为

\[
\frac{\partial \ell_i}{\partial z_{ij}}
=v_i(\mathbf{1}[y_i=j]-q_{ij})
\left(
\gamma\frac{p_i\log p_i}{1-p_i}-1
\right),
\]

其中 \(q_{ij}\) 是第 \(j\) 类 softmax 概率。`p_i=1` 时困难度和导数都为零，不会发生除零。

## 边界契约

- 空类别保留独立 `ClassStat(empty=True, alpha=None)`，不会并入相邻类，也不会从逐类输出中消失。
- 长尾类按唯一案例数计算有效样本数。单案例类的有效样本数为 1，类别因子为 1。
- 重复案例默认按 `case_id` 去重，只保留第一次出现。重复会计入 `duplicate_cases`，不会增加类别频次、权重和或目标。
- 极高置信误判没有阈值过滤。`p_i` 越小，`(1-p_i)^gamma` 越接近 1，误判案例会保留并获得高困难权重。
- 节点 ID 只用于审计和路由标识。节点顺序打乱、案例重排或不均匀切批后，按类别聚合的结果与集中式参考一致。
- 尾批作为普通分片处理，使用同一全局归一规模，不单独归一。
- `evaluate_chunks()` 要求所有分片大小为正且总和等于唯一案例数，否则抛出 `ValueError`。

## 精确参考与流式对拍

`centralized_reference()` 使用 `Decimal` 精度 70 独立计算 softmax、对数、focal 权重、目标和导数。流式引擎使用 float64，但所有比较以集中式参考为准。

验收脚本固定随机种子生成 28 组数据，覆盖 4 到 10 个类别、空类、单案例长尾类、零权重、高置信误判、重复案例、节点乱序、不同 \(\beta\) 和 \(\gamma\)。每组同时比较整批、切批和重排路径：

- 总目标。
- 基础样本权重和与有效案例权重和。
- 唯一案例数和重复案例数。
- 每个类别的空状态、计数和类别因子。
- 每个类别的目标分量。
- 每个类别对每个 logit 的导数。

目标、逐类导数和有效案例权重的相对差异闸门为 `1e-6`。最近一次验收观察到的最大相对差异为 `1.0799e-13`。

## 性能和临时空间

基准比较两条路径：

1. 逐案例基线物化完整 `CaseContribution`，再写入聚合状态。
2. 融合路径执行同一套去重、全局类别规划和归一规模计算，不需要逐案例输出时不保存案例对象，只维护逐类目标和导数充分统计量。

临时空间使用 `tracemalloc` 测量融合累加器的峰值附加内存。去重身份表和全局类别规划属于所有节点共享的持久元数据，不计入单节点临时工作区。逻辑案例记录按案例 ID、标签、两组 \(K\) 个 float64 向量和五个 float64 标量估算：

\[
N((2K+5)\times 8+64).
\]

最近一次默认基准（120,000 个案例、8 类、5 轮）结果保存在 `artifacts/acceptance-report.json`。本次验收结果为：

- 最近一次完整验收加速比约 `2.34x`，高于 `1.8x` 闸门。
- 融合临时空间比例约 `0.0077`，低于 `0.15` 闸门。
- 基准在计时后比较两条路径的目标，确保性能路径没有改变数学口径。

机器负载会影响绝对案例每秒数值，严格判断使用同一进程内的相对加速比和临时空间比例。

## 目录

```text
hard_focus/model.py       数据模型、配置和 JSON 字典兼容输入
hard_focus/reference.py   Decimal 集中式精确参考
hard_focus/engine.py      float64 融合引擎、分片累加和逐案例基线
hard_focus/benchmark.py   确定性吞吐和临时空间基准
tests/                    12 个单元测试
acceptance.py             816 项固定随机对拍和性能验收
examples/basic_usage.py   最小可运行示例
run_all_tests.sh          编译、单元测试和验收入口
artifacts/                验收 JSON 与测试日志
```
