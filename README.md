# feature-drift-audit

训练与线上特征分布差异评估组件。项目使用零第三方依赖的 Rust 实现，把多維向量投影到由训练协方差确定的 PCA 标准轴和正则化 Mahalanobis 半径，再用固定宽度分箱计算 Wasserstein-1、PSI、JSD、TVD 与 delta 方法区间。核心状态只随维度和箱数增长，不保存样本，因此适合百万级流式特征。

一键验证：

```bash
./scripts/run_checks.sh
# 或只运行编排验收
python3 acceptance.py
# 或运行 Rust 测试与内置验收
cargo test --release --all-targets
cargo run --release --bin drift-audit -- acceptance
cargo run --release --bin drift-audit -- benchmark \
  --records 1000000 --dimension 8 --rounds 5
```

`python3 acceptance.py` 会构建 release、运行 19 项 Rust 验收、执行百万记录基准，并把 `demo` 连续运行 3 次后比对三个 JSON 报告的 SHA-256。当前机器上的产物见 [artifacts/acceptance-report.json](artifacts/acceptance-report.json)、[artifacts/benchmark-report.json](artifacts/benchmark-report.json) 和 [artifacts/python-acceptance-report.json](artifacts/python-acceptance-report.json)。

## 需求与实现对照

| 题面要求 | 实现和验证 |
| --- | --- |
| 来源批次变化 | `TrainingAccumulator` 与 `SideSketch` 分别记录 `batch_count`、`empty_batch_count`、`nonempty_batch_count`；统计量是可交换、可合并的定长求和与计数。验收用 377/512 不等长切块和原顺序对比。 |
| 重复特征或重复向量 | 重复记录按经验分布权重保留，不去重、不压缩计数。验收构造了两条完全相同的训练向量和两条相同线上向量，断言总数、缺失数和有效数。 |
| 缺失向量 | `Record::Missing` 单独计入 `missing_records`；长度错误或非有限坐标计入 `invalid_records`。缺失记录不进入直方图分母，但保留在数据质量计数中。 |
| 整体尺度变化 | PCA 轴按训练特征值正则化标准差归一化，Mahalanobis 半径使用同一协方差尺度。报告同时给出 `scale_ratio_radius`，可区分“共同表示尺度变化”和“线上相对训练的尺度漂移”。 |
| 样本乱序 | 所有计数和矩阵累加与行顺序无关；Welford 均值/协方差只依赖求和。验收比较原顺序、固定种子置换和不同切块，判定不变，主分数差小于 `1e-8`。 |
| 连续重跑完全相同 | 核心评估不使用系统时间、OS 随机数或 HashMap 随机迭代。合成数据使用固定种子 SplitMix64；报告 JSON 不含时间戳。验收在同进程重复 5 次比较 canonical JSON 和指纹，Python 编排再比较 3 次 CLI 产物哈希。 |
| 差异量贴近精确样本 | 512 个 PCA 轴箱和 256 个半径箱使分箱 W1 与排序精确 W1 的最大误差为 `4.78e-4`。强漂移半径的精确 W1 为 `2.180451`，流式分箱值为 `2.180028`。 |
| 误差估计和置信范围 | 每个 W1 分量给出 multinomial delta 标准误、95% 采样区间，并额外加入分箱界得到 robust CI；总 `drift_index` 用梯度传播标准误。验收用 160 次固定种子精确 W1 bootstrap 对照，区间宽度比为 `0.885`，端点落在同一量级。 |
| 统一旋转或缩放不能反转结论 | 共同正交变换后，训练协方差的特征向量一起旋转；Jacobi 特征分解按特征值降序并固定符号，标准化坐标和 Mahalanobis 半径在精确数学意义下不变。验收覆盖旋转、`2.3x`、`0.37x`、负缩放 `-1.7x` 和纯缩放；稳定场景仍为 `stable`，漂移场景仍为 `drift`，主分数相对变化小于 `1e-3`。独立 Euclidean energy distance 还验证了旋转加 2 倍缩放后结果严格变为 2 倍。 |
| 每秒处理 100 万条特征 | 最终 `scripts/run_checks.sh` 中的百万记录、8 维、5 轮基准中位吞吐为 `13,059,737 records/s`，最低一轮 `12,552,779 records/s`，折合约 1.04 亿标量特征/秒。同机多个评测任务并行时也曾测到中位 `11,430,763 records/s`。闸门固定为 `1,000,000 records/s`。 |
| 占用低于原始特征 25% | 百万条 8 维 f64 原始特征为 `64,000,000` 字节；固定摘要状态为 `36,840` 字节，比例 `0.000575625`，即 `0.0576%`。基准进程 `/proc/self/status` 的 `VmHWM` 约 `2.86 MB`，相对原始数据约 `4.5%`。 |
| 占用超预算、随机序列变化或顺序影响判定均不合格 | `acceptance.py` 解析 JSON 闸门，任一吞吐、内存、检查失败或三次哈希不一致都返回非零；Rust 验收包含顺序、变换和确定性断言。 |
| 空批次明确状态，不沿用上一轮 | `empty_training`、`empty_online`、`empty_batch_only` 和 `single_valid_sample` 都有独立状态与 `indeterminate` 判定，CI 字段为 `null`。验收按“漂移轮 → 空批次轮 → 稳定轮”连续调用同一 fitted profile，确认空轮不返回旧 CI，后续稳定轮重新计算。 |
| 单批次明确状态 | 一个非空批次会报告 `batch_state="single_batch"`；只有一条有效向量时报告 `status="single_valid_sample"`，不伪造置信区间。 |

## 统计口径

设训练有效向量为 \(a_i\in\mathbb R^d\)，线上有效向量为 \(b_j\in\mathbb R^d\)。组件先在训练侧用稳定 Welford 累加得到均值 \(\mu_T\) 和总体协方差 \(C_T\)，再用确定性 cyclic Jacobi 求特征值 \(\lambda_k\) 和特征向量 \(v_k\)。

对每个向量计算：

\[
z_k=\frac{v_k^\top(x-\mu_T)}{\sqrt{\max(\lambda_k,10^{-14}\lambda_{\max})}},
\qquad
r=\sqrt{\sum_{k=1}^{d}z_k^2}.
\]

`z_k` 是训练 PCA 标准轴坐标，`r` 是正则化 Mahalanobis 半径。共同正交旋转会同时旋转 \(\mu_T,C_T,V\)，共同缩放会被特征值平方根归一化抵消；因此这些量不依赖输入坐标系的朝向和统一量纲。

每个 PCA 轴使用 `[-8, 8]` 内 512 个等宽箱和两个尾部桶，半径使用 `[0, 12]` 内 256 个等宽箱和一个溢出桶。箱计数是精确整数。对同一组有序代表点，W1 估计为：

\[
\widehat W_1=\sum_j |F_T(r_j)-F_O(r_j)|\,(r_{j+1}-r_j).
\]

报告中的主差异量是所有 PCA 轴和半径 W1 的 RMS：

\[
D=\sqrt{\frac{1}{d+1}\left(\sum_{k=1}^{d}W_{1,k}^2+W_{1,r}^2\right)}.
\]

默认判定阈值为 `D < 0.08` 时 `stable`，`0.08 <= D < 0.25` 时 `watch`，`D >= 0.25` 时 `drift`。阈值只是只读分类参数，不参与计数或分数计算，可通过 `DriftConfig` 修改。

每个直方图分量还输出 PSI、JSD 和 TVD，便于与既有风控 PSI 口径对照。PSI 使用原始占比计算差值，仅对数参数把零概率替换为 `1e-12`；JSD 使用自然对数并按 `0 ln 0 = 0` 处理零项。

区间采用固定箱上的 multinomial delta 方法。若观测累计差符号固定，W1 可写成桶系数的线性统计量；其方差由 \(\sum p_jc_j^2-(\sum p_jc_j)^2\) 和两侧样本量估计。`robust_ci` 再加上箱宽形成的离散化界。该区间是对当前分箱统计量的抽样不确定性估计；精确样本对照和 bootstrap 验证见验收报告。

## 命令行

```bash
# 内置确定性压力场景，写出 stable/drift/rotated-scaled 三份 JSON
cargo run --release --bin drift-audit -- demo

# 19 项验收，默认写 artifacts/acceptance-report.json
cargo run --release --bin drift-audit -- acceptance

# 百万级吞吐和内存基准
cargo run --release --bin drift-audit -- benchmark \
  --records 1000000 --dimension 8 --rounds 5 \
  --output artifacts/benchmark-report.json

# CSV 文件评分。每行是一个 d 维向量，首行可以是表头；
# 整行写成 missing/null/none/na/n/a 表示缺失向量。
cargo run --release --bin drift-audit -- score-csv \
  --train examples/data/train.csv \
  --online examples/data/online-stable.csv --dimension 4 \
  --output artifacts/example-csv-stable.json
cargo run --release --bin drift-audit -- score-csv \
  --train examples/data/train.csv \
  --online examples/data/online-drift.csv --dimension 4 \
  --output artifacts/example-csv-drift.json
```

仓库自带的 600 行示例包含表头、重复行和 50 个 `missing` 标记。当前结果中稳定示例 `D=0.0621` 判 `stable`，漂移示例 `D=0.8689` 判 `drift`。

退出码约定：验收或基准闸门失败返回 `1`，文件写入或参数错误返回 `2`，成功返回 `0`。

## 库 API

```rust
use feature_drift_audit::{
    evaluate, DriftConfig, Record, SideSketch, TrainingAccumulator,
};

let dimension = 8;
let mut training_acc = TrainingAccumulator::new(dimension)?;
for batch in training_batches {
    let records: Vec<Record<'_>> = batch
        .iter()
        .map(|row| match row {
            None => Record::Missing,
            Some(vector) => Record::Vector(vector),
        })
        .collect();
    training_acc.add_batch(&records);
}
let profile = training_acc.finish();

let mut training_hist = SideSketch::new(&profile);
for batch in training_batches {
    let records: Vec<Record<'_>> = batch
        .iter()
        .map(|row| match row {
            None => Record::Missing,
            Some(vector) => Record::Vector(vector),
        })
        .collect();
    training_hist.add_batch(&profile, &records);
}

let mut online_hist = SideSketch::new(&profile);
for batch in online_batches {
    let records: Vec<Record<'_>> = batch
        .iter()
        .map(|row| match row {
            None => Record::Missing,
            Some(vector) => Record::Vector(vector),
        })
        .collect();
    online_hist.add_batch(&profile, &records);
}

let report = evaluate(
    &profile,
    &training_hist,
    &online_hist,
    &DriftConfig::default(),
);
println!("{} {} {:?}", report.status, report.verdict, report.drift_index);
```

一次性自有数据可直接使用 `feature_drift_audit::evaluate_rows(dimension, &train, &online, &config)`，输入类型为 `Vec<Option<Vec<f64>>>`。

## 状态语义

| `status` | 含义 | `verdict` | 置信区间 |
| --- | --- | --- | --- |
| `ready` | 两侧至少各有 2 个有效向量 | `stable` / `watch` / `drift` | 输出 |
| `empty_training` | 训练侧没有有效向量 | `indeterminate` | `null` |
| `empty_online` | 当前线上轮次没有有效向量 | `indeterminate` | `null` |
| `single_valid_sample` | 任一侧只有 1 个有效向量 | `indeterminate` | `null` |

批次状态另有 `unbatched`、`empty_batch_only`、`single_batch`、`single_nonempty_batch_with_empty_chunks` 和 `multi_batch`。空批次只增加计数和状态，不会清空或复用另一个轮次的报告。

## 目录结构

```text
Cargo.toml
src/
  lib.rs          # 公共导出
  main.rs         # demo / acceptance / benchmark CLI
  rng.rs          # 固定种子 SplitMix64
  linalg.rs       # Jacobi 特征分解、确定性正交矩阵
  sketch.rs       # 训练协方差、PCA profile、定长直方图
  metric.rs       # W1/PSI/JSD/TVD、delta CI、JSON 报告
  pipeline.rs     # 批次/一次性评估入口
  synth.rs        # 多重扰动压力数据和精确 W1/energy 参考
  benchmark.rs    # 吞吐、状态内存、VmHWM
  csv_io.rs       # 零依赖 CSV 流式输入和 score-csv 命令
  acceptance.rs   # 19 项端到端验收
tests/parity.rs   # 4 个 release 集成测试
acceptance.py     # Python 标准库验收编排
run_all_tests.py  # cargo test + acceptance.py
scripts/run_checks.sh
artifacts/        # 运行报告和日志（不进入代码提交）
```

## 口径边界

这个组件没有把某一种未指定的“漂移分数”伪装成唯一标准答案。它固定了可复现的 canonical coordinate、箱宽、W1 估计和区间方法，并在同一套数据上用独立排序 W1、bootstrap 和 pairwise energy 做对照。对于近边界样本，浮点末位和分箱离散化仍可能影响小数位；验收保护的是计数、精确参考误差、区间量级以及变换/顺序后的判定，而不是承诺任意阈值附近的连续分数都与某个外部实现逐位相同。
