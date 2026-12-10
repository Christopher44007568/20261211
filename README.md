# 尾部依赖统计器（Tail Dependence Estimator）

一个零第三方依赖的 Rust 流式秩统计组件，用于在持续分片数据上计算四个联合尾部象限的计数、联合尾部概率、方向和区间端点。实现不使用全局相关系数替代联合尾部，也不把缺失观测补成上尾事件。

## 语义定义

输入记录是成对的 `(x, y)`。只有两个坐标都可解析为有限数值的记录进入联合统计。`null`、空 CSV 字段、`NA`、`NaN` 等会计入缺失或无效样本，并从所有尾部事件中排除。`Infinity` 作为可排序的极端值保留。

显式尾部预算 `K` 是每个坐标每一侧选择的极端秩位置数。以上尾为例，将坐标升序排序后取第 `n-K` 个位置的值作为边界；所有等于边界值的重复秩组整体纳入尾部，因此不会拆分并列秩。下尾对称地取前 `K` 个位置的边界。

同时计算四个象限：

- `uu`：X 上尾且 Y 上尾，对应上尾同向依赖。
- `ll`：X 下尾且 Y 下尾，对应下尾同向依赖。
- `ul`：X 上尾且 Y 下尾。
- `lu`：X 下尾且 Y 上尾。

每个象限输出：

- `joint_count`：同时落在两个对应尾部秩集合中的完整配对数。
- `joint_tail_probability = joint_count / complete_pairs`。
- 两个边际尾部计数。重复秩采用整体纳入规则，因此边际计数可能大于 `K`。
- `conditional_y_given_x = joint_count / marginal_x_count`。
- `conditional_x_given_y = joint_count / marginal_y_count`。
- 相对独立期望 `marginal_x_count * marginal_y_count / n` 的比值和关联方向。
- 联合概率的 Clopper-Pearson 精确二项区间端点。
- 原始尺度边界值、观测极值和边界并列组的平均秩。

`direction` 和 `primary_quadrant` 默认从四个精确联合象限中按观测/独立比值选择最强方向；也可以通过 `--focus upper|lower|cross` 固定关注方向。所有四个象限始终都会计算并返回。

严格递增的仿射或其他严格单调变换只改变原始数值端点，不改变排序、并列关系、秩计数和方向。严格递减变换会交换上下尾标签，这是秩顺序反转的正确数学结果。

## 流式与分片

核心 `TailEstimator` 不保存原始样本。每个坐标的上/下尾各维护一个并列秩组计数表和堆窗口，联合层维护只包含活跃秩组的双向稀疏计数索引。固定预算 `K` 下，状态规模随活跃尾部秩水平和这些秩组形成的联合单元增长，不随总样本数保存全量原始记录。

连续分片可以反复调用 `add_pairs` 或 CLI 的多个 `--input` 参数；所有分片进入同一个估计器，最终结果与一次性整批计算一致。CLI 的 `--tail-probability Q` 会先扫描全部输入中的完整配对数，再转换为 `K = ceil(Q * n)`，然后使用同一个固定秩预算处理所有分片。需要严格流式且样本量未知时，应直接使用 `--tail-count K` 或库 API `TailBudget::count(K)`。

## 构建与验收

环境使用 Rust 1.100，不需要联网下载 crate。

```bash
cargo build --release
cargo test --release
cargo clippy --release --all-targets -- -D warnings
./run_all_tests.sh
```

`acceptance.py` 只使用 Python 标准库。它会构建 release 二进制、运行 Rust 测试、生成重复秩、极小尾部、空样本、缺失值、尺度变换、CSV/JSONL 和多分片场景，并用独立的 Python 全量排序参考与 Clopper-Pearson 区间逐项核对。它还运行 100 万条记录的三轮基准，门限为中位数不低于每秒 100 万条。

最近一次完整验收结果写入：

- [artifacts/acceptance-report.json](artifacts/acceptance-report.json)
- [artifacts/benchmark-report.json](artifacts/benchmark-report.json)

最后一次 `./run_all_tests.sh` 的三轮 100 万条基准中位数约 `1.40e6` 条/秒，各轮约 `1.18e6` 至 `1.61e6`；单独运行五轮固定预算基准的中位数约 `1.58e6`，均高于 `1e6` 门限。

## CLI 示例

JSONL 输入，每行包含 `x` 和 `y`：

```bash
./target/release/tail-dependence estimate \
  --input samples.jsonl \
  --tail-count 50 \
  --confidence 0.95 \
  --focus auto
```

按 5% 尾部概率处理多个持续分片：

```bash
./target/release/tail-dependence estimate \
  --input shard-001.jsonl \
  --input shard-002.jsonl \
  --input shard-003.jsonl \
  --tail-probability 0.05 \
  --output artifacts/tail-report.json
```

CSV 支持带 `x,y` 表头，也支持无表头的前两列。空字段表示缺失：

```bash
./target/release/tail-dependence estimate \
  --input samples.csv \
  --format csv \
  --tail-count 8
```

运行基准：

```bash
./target/release/tail-dependence bench \
  --records 1000000 \
  --rounds 3 \
  --tail-probability 0.05
```

## Rust API 示例

```rust
use tail_dependence::{Focus, TailBudget, TailEstimator};

let budget = TailBudget::count(50)?;
let mut estimator = TailEstimator::new(budget, 0.95)?
    .with_focus(Focus::Auto);

estimator.add_pairs([(1.0, 10.0), (2.0, 20.0), (3.0, 30.0)]);

let report = estimator.report();
println!("{}", report.to_json());
```

已知完整样本数 `n` 时，概率预算可以转换为显式秩预算：

```rust
let budget = TailBudget::probability(0.05, 1_000_000)?;
assert_eq!(budget.count_value(), 50_000);
```

独立整批参考位于 `tail_dependence::batch_reference`，供测试和外部核对使用。

## 目录结构

- `src/config.rs`：尾部预算、置信度和方向配置。
- `src/rank.rs`：保证排序、哈希和 `-0.0` 一致的秩键。
- `src/window.rs`：并列秩感知的增量尾部窗口和边界/平均秩计算。
- `src/joint.rs`：双向稀疏联合秩组计数索引。
- `src/interval.rs`：纯 Rust Lanczos 对数伽马、不完全 Beta 和 Clopper-Pearson 区间。
- `src/estimator.rs`：流式估计器和报告组装。
- `src/reference.rs`：独立全量排序批处理参考。
- `src/report.rs`：报告结构和确定性 JSON 序列化。
- `src/json_min.rs`、`src/cli.rs`、`src/main.rs`：零依赖输入解析和命令行。
- `tests/stream_parity.rs`：分片等价、边界、缺失、单调变换和状态规模回归测试。
- `acceptance.py`：端到端交叉验证和性能门限。
