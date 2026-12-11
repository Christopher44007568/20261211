# Brier 概率分解流式组件

这个项目用 C++20 实现加权二分类概率预测的 Murphy Brier 分解。核心状态只保存已经出现的精确概率水平及其充分统计量，不保存样本，也不使用会合并相邻概率的固定宽度桶。

验收器 `acceptance.py` 只使用 Python 标准库，会自动编译 C++ 核心、运行单元测试、用 80 位 `Decimal` 独立计算整批参考、比较单批和乱序分片结果，并执行每秒 200 万条的性能闸门。

## 一键验证

需要 `g++` 或 `clang++` 支持 C++20，以及 Python 3.10 以上版本。项目没有第三方运行时依赖。

```bash
./scripts/run_checks.sh
```

也可以分别运行。

```bash
make test
python3 acceptance.py
```

完整机器报告写入 `artifacts/acceptance-report.json`，精简摘要写入 `reports/acceptance-summary.json`。最近一次本机验收包含 3001 项检查并全部通过，所有分解项和计数相对高精度参考的最大误差为 `7.11e-15`，低于要求的 `1e-10`。

最后一次完整运行时机器上有多个并行任务，200 万条、100000 个概率水平、15% 缺失标签的核心热路径五轮中位吞吐为 `14,648,728 records/s`，最低一轮为 `10,428,657 records/s`。包含 JSONL 解析、CLI 进程和结果写出的 200 万条端到端测试为 `4,033,879 records/s`，仍高于 `2,000,000 records/s` 闸门。性能数字会随机器负载变化，验收脚本以当次测量的中位值判定。

## 统计口径

设有效记录为 \(i=1,\ldots,n\)，预测概率为 \(p_i\in[0,1]\)，二值标签为 \(y_i\in\{0,1\}\)，非负权重为 \(w_i\)。缺失标签记录在进入任何分组和分母之前被排除。

对每个完全相同的概率水平 \(k\)，维护

\[
W_k=\sum_{i:p_i=k}w_i,\qquad
P_k=\sum_{i:p_i=k}w_i y_i,\qquad
L_k=\sum_{i:p_i=k}w_i(p_i-y_i)^2.
\]

全局权重和正标签权重为

\[
W=\sum_k W_k,\qquad P=\sum_k P_k,\qquad \bar y=P/W.
\]

每个水平的加权正例率为 \(q_k=P_k/W_k\)。报告指标为

\[
\text{Brier}=\frac{\sum_k L_k}{W},
\]

\[
\text{REL}=\frac{1}{W}\sum_{k:W_k>0}W_k(p_k-q_k)^2,
\]

\[
\text{RES}=\frac{1}{W}\sum_{k:W_k>0}W_k(q_k-\bar y)^2,
\]

\[
\text{UNC}=\bar y(1-\bar y).
\]

满足 Murphy 恒等式

\[
\text{Brier}=\text{REL}-\text{RES}+\text{UNC}.
\]

输出同时给出直接加权 Brier、分解式 Brier 和 `identity_gap`，便于检查数值恒等性。

## 概率水平与空桶语义

分组键是 `double` 概率的 IEEE-754 位模式。相同数值的预测，包括重复出现的概率，都会进入同一个水平。`0.12` 和 `0.18` 这样的相近概率不会因为落入同一个固定区间而被合并。

本项目不把固定宽度桶用于要求与整批参考一致的分解。验收中的固定桶反例使用 `0.12` 全正例和 `0.18` 全负例，精确 REL 为 `0.4034`，而把两者放入同一个 `[0.1,0.2)` 桶并使用桶中心计算会得到 `0.1225`，误差达到 `0.281`。验收明确断言这一掩盖效应存在，并要求本实现输出精确水平结果。

权重总和为零的概率水平仍保留在 `levels` 中，JSON 的 `empty` 为 `true`，其正例率和分解贡献为 `null` 或零，不进入 REL、RES 和总分分母。不同概率水平不会被静默合并。某个分片没有某个概率水平时，该分片的映射中没有对应键，合并分片时按键并集相加。空分片文件可以正常输入。

缺失标签使用 `has_label=false` 表示。它只增加 `counts.missing_label`，不会被当作 `y=0`，也不会创建反例计数或概率桶。

## 命令行用法

先构建。

```bash
make
```

分析单个 JSONL 文件。

```bash
./build/brier-cli analyze examples/brier-records.jsonl
```

把多个乱序分片分别加载为累加器后合并，并写出 JSON 报告。

```bash
./build/brier-cli merge shard-000.jsonl shard-001.jsonl shard-002.jsonl \
  --output report.json
```

运行确定性性能基准。

```bash
./build/brier-cli benchmark \
  --records 2000000 \
  --levels 100000 \
  --rounds 5 \
  --missing-ratio 0.15
```

### 输入格式

JSONL 每行一个对象，支持以下字段别名。

| 含义 | 支持的键 |
| --- | --- |
| 预测概率 | `p`, `prob`, `probability`, `prediction`, `forecast` |
| 标签 | `y`, `label`, `target`, `actual`, `outcome` |
| 样本权重 | `w`, `weight`, `sample_weight`, `weights` |

标签可以是 `0`、`1`、`true`、`false`、`yes`、`no`。缺失标签可以写成 JSON `null`、空字符串、`missing`、`null`、`none`、`na` 或 `n/a`。权重省略时默认为 `1.0`。

CSV 文件首行需要表头，列名使用相同别名。示例文件包含缺失标签和零权重空水平。

### 输出字段

顶层包含 `status`、`shard_count`、`counts`、`state`、`weighted`、`metrics` 和按概率排序的 `levels`。

`counts.valid` 是具有合法二进制标签和合法概率、权重的记录行数，包含零权重记录。`weighted.total_weight` 是这些有效记录的权重和。这样样本权重不会与未加权行数混淆。

没有有效标签记录或总权重为零时，`status` 为 `empty`，原因在 `empty_reason`，所有比率和指标为 `null`，命令仍以退出码 0 结束。

## C++ 库 API

头文件是 `include/brier_decomposition/brier.hpp`，没有额外链接依赖。

```cpp
#include "brier_decomposition/brier.hpp"

brier::Accumulator accumulator;

for (const auto& record : records) {
    accumulator.add(brier::Record{
        record.probability,
        record.weight,
        record.label,
        record.has_label,
    });
}

for (const auto& shard : shards) {
    brier::Accumulator partial;
    for (const auto& record : shard) {
        partial.add(record);
    }
    accumulator.merge(partial);
}

const brier::Report report = accumulator.finish();
const double brier_score = static_cast<double>(*report.brier_score);
```

`Accumulator` 不保存输入记录。每个不同概率键对应一个 `LevelState`，其中只有计数和四个长双精度充分统计量。`merge` 合并计数和统计量，因此分片顺序、切分大小和输入排列不改变数学结果，只有浮点求和顺序带来的末位差异。

## 需求覆盖

| 题面要求 | 实现和验证 |
| --- | --- |
| 重复概率 | 以概率位模式作为映射键，相同预测只形成一个水平。C++ 测试和 18000 条、101 个概率水平的随机验收检查每水平计数。 |
| 空桶 | 零权重水平保留并标记 `empty=true`，不参与分母和分解项。随机分片还包含空文件，验收检查分片数和合并计数。 |
| 样本权重 | 所有计数、正例率、REL、RES、UNC 和 Brier 都使用加权充分统计量。验收用 `0.25`、`0.5`、`1`、`1.5`、`2` 等权重与 80 位 Decimal 参考逐项比较。 |
| 缺失标签 | 缺失标签单独计数并在分组前跳过。500 条全缺失输入返回 `empty` 和空指标，样例中 `y:null` 不进入反例计数。 |
| 乱序分片 | 随机记录被切成最多 137 条的 263 个分片并附加空分片，通过 `merge` 合并。原顺序、再次随机排列和分片合并分别与整批 Decimal 参考比较。 |
| 全部预测相同 | 10000 条 `p=0.375` 数据包含缺失标签和不同权重，单批和四个 2500 条分片的 RES 均为 0，`identity_gap` 为 0。 |
| 高精度一致 | Python Decimal 参考使用 80 位精度，比较总分、REL、RES、UNC、分解值、有效计数和每个水平。全部场景最大误差 `7.11e-15`，满足 `1e-10`。 |
| 总分恒等 | 直接 Brier 与 `REL-RES+UNC` 同时输出；全相同场景数值恒等误差为 0，普通随机场景也远低于容差。 |
| 吞吐 | 最后一次验收在并行负载下仍测得核心热路径中位 `14,648,728 records/s`、最低轮 `10,428,657 records/s`，包含解析和输出的 200 万条 JSONL 端到端为 `4,033,879 records/s`，闸门固定为 200 万条每秒。 |
| 状态增长 | 状态是 `unordered_map<uint64_t, LevelState>`，规模等于不同概率水平数。100000 个配置水平的基准确认生成了 100000 个状态项。 |
| 固定桶错误 | 不使用固定宽度桶计算目标指标，并加入 `0.12/0.18` 反例证明固定桶会把 REL 从 `0.4034` 掩盖成 `0.1225`。 |

## 目录

```text
include/brier_decomposition/brier.hpp   流式累加器、合并和分解公式
src/brier_cli.cpp                      JSONL/CSV、analyze、merge、benchmark
tests/test_brier.cpp                    C++20 边界和合并单元测试
acceptance.py                           编译、Decimal 参考、场景和性能验收
Makefile                                构建和单元测试入口
scripts/run_checks.sh                   一键运行单元测试和完整验收
examples/brier-records.jsonl            小型可运行样例
reports/acceptance-summary.json         最近一次验收的精简摘要
```

Repository initialized for 20261211.
