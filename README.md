# Sparse Embedding Bag

面向多 worker 训练的精确稀疏嵌入袋层。实现覆盖重复 ID、哈希碰撞、空袋、
`None`/`-1` 缺失特征、加权与均值池化、大小悬殊分片、分片乱序和多步 SGD。
包本体只依赖 Python 标准库；热路径提供可选 C++17/ctypes 精确内核，缺少编译
产物或编译器时自动使用数值语义相同的纯 Python 内核。

## 硬契约与当前结果

最终运行 `bash run_acceptance.sh`，完整验收为 **7/7 通过，约 8.8 秒**；
验收子进程发现 12 个测试方法，PyTorch 对照也通过。可提交的摘要在
[`reports/acceptance-report.json`](reports/acceptance-report.json)，
完整运行日志和原始基准在 `artifacts/`。

| 要求 | 实现与验证 | 实测 |
| --- | --- | --- |
| 梯度和出现次数与稠密参考一致 | `DenseEmbeddingBagReference` 逐位置累加；验收比较每个 ID 的计数、梯度、输出和更新后参数 | float64 随机多分片最大相对误差约 `2.9e-14` |
| 哈希碰撞不丢失、不串槽 | 开放寻址表保存精确 `int64` ID，找到槽位后逐字比较；强制所有哈希到同一槽的链上测试通过 | 三个碰撞 ID 的计数和梯度逐值正确 |
| 参数相对误差 `< 1e-6` | 5 个 process worker 训练步、float32 参数、mean 袋、8 分片对账 | 固定种子下最大相对误差 `0.0` |
| 分片换序一致 | 结果按全局袋编号和分片名形成规范顺序合并；测试 inline/thread/process 与正序、逆序、随机排列 | 11 个测试方法全部通过，含真实进程池 |
| 吞吐 ≥ 普通稠密更新 2 倍 | 同一 ragged 工作负载对比标量稠密 `vocab × dim` 更新；稀疏路径使用 C++ 内核和 16 worker | 最近验收基准 `4.78x`，多次 process 运行约 `4.1x–5.6x`，thread 原生路径约 `6.13x` |
| 紧凑存储 ≤ 有效非零项的 1.4 倍 | 精确 ID、计数、参数、槽位表的紧凑 `array` 字节和除以 `U·dim·dtype_bytes` | dim32/float32 工作负载 `1.1712`；dim16/float32、12000 ID 压力测试 `1.3398` |
| 未出现 ID 不计更新 | 只有输入中非缺失且成功注册的 ID 才建表、计数和累积梯度；空袋和全缺失批次返回空表 | 专门断言 `table.size == 0`、梯度长度为 0 |

性能和内存的冻结摘要见
[`reports/benchmark-report.json`](reports/benchmark-report.json)，
工作区 `artifacts/` 还保留多次运行的 `benchmark-*.json` 和日志。共享主机负载会影响绝对计时，
因此验收脚本使用固定种子、warmup、多轮计时和明确阈值。

## 快速开始

```bash
# 可选但推荐：构建 C++ 精确热路径
bash scripts/build_native.sh

# 运行全部单元测试（有本机 torch 时会自动运行可选对照）
python3 run_all_tests.py

# 端到端硬闸门，生成 artifacts/ 和 reports/ 下的 JSON 报告
bash run_acceptance.sh

# 最小示例
python3 examples/quickstart.py

# 单独运行性能/内存基准
python3 bench/benchmark.py --iters 5 --warmup 2 \
  --output artifacts/benchmark-latest.json
```

运行时不需要 NumPy、PyTorch、pytest 或编译器。C++ 库是加速路径，不是正确性
依赖。仓库已包含当前 x86_64 Linux 的预编译
`sparse_embedding_bag/native/libseb.so`；`make` 可从
[`native/seb_kernel.cpp`](native/seb_kernel.cpp) 重建。

## 基本 API

```python
from sparse_embedding_bag import SparseEmbeddingBagLayer

layer = SparseEmbeddingBagLayer(
    dim=32,
    dtype="f",          # "f" = float32 参数，"d" = float64 对账
    backend="process",  # "inline" | "thread" | "process"
    num_workers=16,
    init_scale=0.0,     # 新 ID 默认零参数；也可设置确定性初始化幅度
    seed=20261211,      # SplitMix64 哈希种子
)

result = layer.train_batch(
    ids=[3, 3, -1, None, 7, 3],
    offsets=[0, 0, 4, 6],   # 长度 bags + 1；相邻相等表示空袋
    grad_output=[[0.0] * 32, [0.2] * 32, [0.3] * 32],
    lr=0.01,
    mode="mean",            # "sum" | "mean"
    num_shards=64,
    return_gradients=True,
)

result.outputs                  # 长度 bags * dim 的扁平 float64 输出
result.count_for_id(3)         # 精确出现次数，重复位置每次都计数
result.gradient_for_id(3)      # 长度 dim 的合并梯度
result.parameter_for_id(3)     # SGD 更新后的参数行
layer.memory_report()          # 紧凑表字节数、容量、探测次数和比值
```

`-1` 是默认缺失哨兵，Python `None` 会归一化为 `-1`。缺失位置仍占据原始
ragged 位置，但不产生输出贡献、不进入 mean 分母、不增加 ID 计数。可以通过
`missing_id` 参数改用其他哨兵。

### 显式大小悬殊分片

```python
from sparse_embedding_bag import BagShard

shards = [
    BagShard(
        ids=[101],
        offsets=[0, 1],
        grad_output=[[0.1] * 32],
        dim=32,
        bag_indices=[10],
        name="tiny",
    ),
    BagShard(
        ids=[...],
        offsets=[0, 120, 4000],
        grad_output=large_flat_gradient,
        dim=32,
        bag_indices=[11, 12],
        mode="mean",
        name="large-skew",
    ),
    BagShard(
        ids=[],
        offsets=[0, 0],
        grad_output=[[0.0] * 32],
        dim=32,
        bag_indices=[13],
        name="empty",
    ),
]

result = layer.train_shards(shards, lr=0.01)
```

`BagShard.bag_indices` 给出每个局部袋在全局批次中的编号。父进程先注册所有
精确 ID，再执行分片；合并时按全局袋编号和分片名排序，因此提交顺序、线程完成
顺序和进程返回顺序都不会改变结果。

## 语义定义

设一个袋的有效位置集合为 `P_b`，位置 `p` 的精确 ID 为 `id_p`，上游梯度为
`g_b`，嵌入参数行为 `W[id_p]`。

- `sum` 无权重时，`out[b,d] = Σ_{p∈P_b} W[id_p,d]`，
  `grad_W[id,d] += Σ_{p∈P_b,id_p=id} g[b,d]`。
- `sum` 带权重 `w_p` 时，每个位置系数为 `w_p`。
- `mean` 无权重时，每个有效位置系数为 `1 / |P_b|`。
- `mean` 带权重时，每个有效位置系数为
  `w_p / Σ_{q∈P_b} w_q`；缺失位置不参与权重和。
- 空袋或全部位置缺失的袋输出零向量。
- 同一个 ID 在同一袋或不同袋中重复出现时，每次都独立累加梯度和计数。
- SGD 为 `W[id] -= lr * grad_W[id]`。只更新本批出现的 ID；未出现 ID 保持
  原状态。若使用稠密参考做整表 SGD，参考会遍历全部词表行，但零梯度行更新量
  为零，因此稀疏结果与之一致。

## 碰撞与内存结构

哈希只负责路由和槽位探测。`SparseTable` 使用并行紧凑数组：

- `row_ids`：每行的精确 signed 64-bit ID。
- `counts`：每个精确 ID 的累计出现次数。
- `params`：`U × dim` 的 float32 或 float64 参数。
- `slot_rows`：开放寻址槽位到稠密行号的 int32 映射，空槽为 `-1`。

查找时由确定性 SplitMix64 计算起始槽，线性探测期间逐字比较
`row_ids[row]`。两个不同 ID 即使哈希到同一槽，也会沿探测链找到各自记录，
不会覆盖、合并或串槽。强制 `slot_hasher=lambda id, capacity: 0` 的测试会
构造完整碰撞链。

内存比值口径是稀疏状态自身的紧凑载荷

```text
ratio = (len(row_ids)*8 + len(counts)*8 + len(params)*itemsize
         + len(slot_rows)*4) / (U * dim * itemsize)
```

该口径衡量精确索引相对于有效非零嵌入参数的额外开销。Python 解释器 RSS、
线程/进程栈以及单分片临时梯度缓冲属于运行时工作集，基准 JSON 单独记录
父进程和子进程最大 RSS。

## 目录

- `sparse_embedding_bag/hashing.py`：SplitMix64 与稳定哈希。
- `sparse_embedding_bag/bags.py`：ragged offsets、缺失值、权重和 mean 系数。
- `sparse_embedding_bag/tables.py`：精确 ID 开放寻址表、计数、参数和内存统计。
- `sparse_embedding_bag/native_backend.py`：ctypes 绑定和合并入口。
- `native/seb_kernel.cpp`：C++17 逐位置精确内核与更新合并。
- `sparse_embedding_bag/workers.py`：inline、thread、fork process 执行后端。
- `sparse_embedding_bag/layer.py`：规范排序、合并、SGD 和结果对象。
- `sparse_embedding_bag/reference.py`：同口径稠密 oracle。
- `tests/`：正确性、碰撞、乱序 worker、多步精度、内存和原生/Python 对位测试。
- `bench/benchmark.py`：固定种子的稀疏多 worker 与稠密更新基准。
- `acceptance.py`：一键硬闸门和 JSON 报告。

## 验证命令

```bash
bash scripts/build_native.sh
python3 run_all_tests.py
PYTHONPATH=/home/hj/.local/lib/python3.12/site-packages \
  python3 -m unittest tests.test_optional_torch_reference -v
bash run_acceptance.sh
```

当前测试套件包含 12 个测试方法，分片乱序测试还覆盖多个 subTest 后端组合。
安装了 PyTorch 时，可选测试会把前向输出和 `EmbeddingBag(mode="mean")`
autograd 梯度逐项比较。
