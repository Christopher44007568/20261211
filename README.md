# UID 5-0063 成员快照加权合并器 `snapmerge`

这是一个零第三方依赖、可独立运行的 Python 3.10+ 组件。训练成员在不同完成时刻留下
模型参数、动量缓冲和平滑（EMA）状态快照；合并器在一个**全新的空输出目录**中重新发现、
核验并合并这些快照。成员可以按任意顺序到达，可以退出后以更高版本重新加入，也可以重复
提交同一版本。最终结果只取决于通过核验的每个成员最高版本快照集合，与到达顺序无关。

验收口径直接对应题目约束：

| 题目要求 | 实现与验证 |
| --- | --- |
| 模型、动量、平滑状态一起合并 | `TensorSpec("model", PARAMETER)`、`("momentum", MOMENTUM)`、`("smooth", EMA)` 走同一条 float64 加权通路 |
| 样本数决定样本权重 | 每个胜出版本的 `sample_count` 作为权重，输出 `Σ nᵢTᵢ / Σ nᵢ` |
| 任意到达顺序一致 | 成员按 ID 字典序处理；17 种随机提交顺序均与独立参考逐元素比较，测试容差 `1e-10` |
| 差异低于千万分之一 | 16 成员 × 3 张量 × 500000 元素基准实测最大绝对误差 `1.78e-15`，门槛 `1e-7` |
| 重复成员不能算两次 | `(member_id, version)` 一次性台账；同一快照路径或不同目录中的同版本副本只纳入一次，后续记为 `duplicate` |
| 成员退出和重新加入 | 磁盘恢复只包含当前输入根中可发现的快照；成员缺席即不贡献。重连后更高版本覆盖旧版本，旧版本后到记为 `stale_version` |
| 等待迟到成员完成版本核验 | `wait_for_members()` 和 CLI `--wait-for-members/--wait-timeout` 轮询清单并重复执行 sha256/张量集校验，只在成员有可用胜出版本后继续 |
| 默认零值/空快照不能混入 | 零张量 `placeholder` 在累加前拒绝；缺失或不匹配张量、损坏字节记为 `tensor_mismatch/malformed` |
| 旧版本不能混入平均 | `--min-version` 版本下限，低于下限拒绝；同成员已有更高版本时，低版本后到也拒绝 |
| 重启 10 秒内完成 | 新进程从磁盘重新恢复；50 万元素规模实测恢复 `1.51s`，契约测试和脚本均断言 `<10s` |
| 状态峰值不高于原状态 1.3 倍 | 两遍流式分块读写；50 万元素 × 3 张量基准中 Python 分配峰值 `2,128,969` 字节，相对一份完整三张量状态 `12,000,000` 字节为 `0.1774` |
| 损失曲线正常也不能掩盖污染 | 被拒绝快照进入 `recovery.json` 的 `rejected` 清单和原因；污染快照的权重绝不进入分母或累加器 |

## 合并语义

设通过核验的成员胜出版本为 `i=1..M`，其样本基数为 `nᵢ`，某一张量的第 `k` 个元素为
`Tᵢ[k]`。所有三类张量使用同一公式：

```text
N = Σᵢ nᵢ
O[k] = Σᵢ (nᵢ / N) · Tᵢ[k]
```

浮点计算全程使用 float64。成员按稳定的成员 ID 排序，每个张量按固定块顺序累加，因此同一组
快照重复恢复时，NPY 张量字节和输出 `manifest.json` 逐字节一致。

生命周期规则按以下顺序执行：

1. 读取小体积 `manifest.json`，建立 `(member_id, version)` 台账。
2. 拒绝未知成员、空占位快照、低于版本下限的快照和重复 `(member, version)`。
3. 对张量文件做 sha256、文件大小、NPY 结构、张量集合和长度核验。失败快照不写台账，修复后
   可以重新提交。
4. 每个成员只保留最高版本。高版本已存在时到达的低版本记为 `stale_version`。
5. 合并时再次流式复校胜出文件，然后按块读取、加权累加并直接写入输出 NPY。
6. 输出 `manifest.json`、合并张量和 `recovery.json`。清单与报告均通过临时文件原子替换。

## 磁盘格式

输入快照目录：

```text
snapshots/
  member-a-v2/
    manifest.json
    tensors/
      model.npy
      momentum.npy
      smooth.npy
  member-b-v1/
    manifest.json
    tensors/
      model.npy
      momentum.npy
      smooth.npy
```

`manifest.json` 的最小结构：

```json
{
  "format": "snapmerge/1",
  "member_id": "member-a",
  "version": 2,
  "sample_count": 1280,
  "tensors": {
    "model": {
      "role": "parameter",
      "file": "tensors/model.npy",
      "numel": 4096,
      "sha256": "..."
    }
  }
}
```

张量当前使用依赖内置 `array` 读写的扁平 float64 NPY v1.0 文件，也支持 float32 和常用整数
dtype 的往返。输出目录必须为空，避免把上一次恢复或默认零值误认为本次结果。

恢复产物：

```text
recovered/
  manifest.json        # 合并版本、总样本数、成员数、输出张量 sha256
  recovery.json        # 耗时、等待耗时、纳入成员、拒绝清单和原因
  tensors/
    model.npy
    momentum.npy
    smooth.npy
```

## 命令行

```bash
# 核验输入并打印台账摘要
python3 -m snapmerge verify snapshots/ duplicates/

# 从空目录执行一次独立恢复
python3 -m snapmerge merge recovered snapshots/ duplicates/ \
  --min-version 1 \
  --deadline 10 \
  --wait-for-members alpha,beta,gamma \
  --wait-timeout 5 \
  --poll-interval 0.02
```

CLI 标准输出是 `recovery.json` 对应的 JSON 报告。存在被拒绝快照时，警告写到 stderr，
进程仍返回 0，因为坏成员已被隔离而不是污染合并。没有任何可纳入快照时返回非零并给出错误。

## Python API

```python
from snapmerge import TensorRole, TensorSpec, recover, wait_for_members

specs = [
    TensorSpec("model", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("smooth", TensorRole.EMA),
]

# 可选：等待两个迟到/重连成员完成清单与校验
wait_for_members(
    ["snapshots"],
    ["alpha", "beta"],
    specs=specs,
    min_version=1,
    timeout_seconds=5.0,
    poll_interval_seconds=0.02,
)

result, report = recover(
    "recovered",
    ["snapshots", "duplicates"],
    specs=specs,
    min_version=1,
    deadline_seconds=10.0,
)

print(result.member_count, result.total_sample_count)
print(report.elapsed_seconds, report.wait_seconds)
print(report.rejected)
```

也可以逐步接收任意顺序到达的目录：

```python
from snapmerge import SnapshotSynchronizer

merger = SnapshotSynchronizer(specs, min_version=1)
for snapshot_path in arrival_order:
    merger.ingest_directory(snapshot_path)

merged = merger.merge()          # 内存中的 float64 array.array
# 或 merger.merge_to_directory("recovered") 流式落盘
```

## 一键验证

```bash
bash scripts/run_checks.sh
```

该脚本依次运行 31 个 `unittest` 测试、端到端生命周期演示和规模闸门。也可以分开运行：

```bash
python3 -m unittest discover -s tests -v
python3 examples/demo_recovery.py
python3 benchmarks/bench_recovery.py \
  --members 16 --numel 500000 --runs 1 --deadline 10
```

最近一次完整基准结果保存在 [`artifacts/bench_recovery.json`](artifacts/bench_recovery.json)：

```json
{
  "members": 16,
  "numel_per_tensor": 500000,
  "tensors": 3,
  "recovery_seconds_median": 1.507905,
  "max_abs_error_vs_reference": 1.7763568394002505e-15,
  "memory_ratio_vs_single_state": 0.1774,
  "within_deadline": true,
  "within_memory_ratio": true,
  "within_tolerance": true
}
```

`scripts/run_checks.sh` 默认使用较小的 `200000` 元素基准，结果写入
[`artifacts/benchmark-check.json`](artifacts/benchmark-check.json)，便于在受限机器上快速复现。
可用 `BENCH_MEMBERS`、`BENCH_NUMEL`、`BENCH_RUNS` 覆盖规模。

## 测试覆盖

- `tests/test_merge_correctness.py`：加权均值、不均匀样本基数、参数/动量/EMA 同权、逆序逐位一致。
- `tests/test_lifecycle.py`：重复版本、高版本优先、旧版本、版本下限、占位快照、未知成员、
  损坏快照修复后重提、混沌事件序列。
- `tests/test_recovery.py`：空目录强制、非空输出拒绝、超时、10 秒预算、篡改隔离、迟到成员。
- `tests/test_npy.py`：NPY 读写、分段读取、缓冲复用、分块写入和坏文件拒绝。
- `tests/test_uid5_0063_contract.py`：当前题面的 17 种到达顺序、负例混入、两次重启字节一致、
  CLI 新进程、迟到成员等待和等待超时。

## 实现说明

- 第一遍只解析清单并维护台账，不加载张量字节。
- 第二遍先流式校验 sha256，再按 `65536` 个元素分块读取。任一时刻的活动数据只有一个块
  累加器和每个成员的一个读取块，内存规模不随成员总数或完整张量总长度线性增长。
- 输出直接通过 `NpyChunkWriter` 追加写入，不先在内存中构造完整输出张量。
- 所有拒绝都保留结构化原因。损坏成员会被隔离，其余成员继续合并，避免单点坏数据导致整次恢复
  失败。
- 不依赖 NumPy、PyTorch 或网络服务；在 Ubuntu 24.04 / Python 3.12.3 上验证。
