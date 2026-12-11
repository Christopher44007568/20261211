# 分群机会均等指标

零第三方依赖的流式分组二分类评估组件。输入可以按乱序分片到达，组件只维护每个群组的四个可加整数计数，并在结果阶段计算各群真正例率（TPR）、假正例率（FPR）及群组间最大差距。空分母返回 `null` 和显式状态，不使用零作为默认值。

## 需求对照

- **整批一致性**：每个群组维护 `[TN, FP, FN, TP]` 四个整数计数。计数加法满足交换律和结合律，分片顺序、片内行序和批次边界都不影响结果。验收脚本独立维护整批参考计数，并逐群比较 TPR、FPR、计数和差距，误差阈值为 `1e-10`。
- **机会均等指标**：
  - `TPR = TP / (TP + FN)`
  - `FPR = FP / (FP + TN)`
  - `tpr_gap = max(TPR) - min(TPR)`
  - `fpr_gap = max(FPR) - min(FPR)`
  - `max_gap = max(tpr_gap, fpr_gap)`
- **空分母显式处理**：零正例群组的 TPR、零负例群组的 FPR 返回 `null`，同时给出 `zero_positive`、`zero_negative` 或 `zero_positive_and_negative` 状态以及 `undefined_denominators`。某个差距缺少至少两个可计算群组时，该差距返回 `null`。`max_gap` 取所有仍可计算的 TPR/FPR 差距中的最大值；两者都不可计算时才返回 `null`。
- **缺失群组不并入其他群**：`None`、空字符串和 `NaN` 群组标签直接抛出 `MissingGroupError`。组件不提供默认群组、填充值或自动归并路径。
- **混合类型和重复计权失败**：同一累加器中字符串群组和整数群组混用会抛出 `GroupTypeError`。四条记录的权重只能是 `0` 或 `1`，权重 `2` 等重复计权会抛出 `InvalidLabelError`。完全相同的个体记录仍按独立观测计数。
- **状态规模**：组件不保存原始记录、分片 ID、行号或去重索引。常驻状态只随实际出现的群组数增长，每个群组固定四个整数计数和一个稀疏字典条目。
- **成本边界**：更新路径对每条记录执行一次群组查找和一次四格计数加法。结果阶段对群组表做一次遍历并同时构造 TPR、FPR、状态和差距，不进行记录级重放。
- **吞吐闸门**：纯标准库 Python 热路径。基准在 200 万条、20 个群组上重复 3 次，最低速率高于 200 万条/秒。乱序分片路径另测并与单次整批更新比较完整计数。

## 安装与快速使用

代码只要求 Python 3.10+。在仓库根目录可直接运行，也可以执行 `pip install -e .`。

```python
from group_equal_opportunity import GroupEqualOpportunity

calculator = GroupEqualOpportunity()
calculator.update([
    ("A", 1, 1),
    ("A", 1, 0),
    ("A", 0, 0),
    ("B", 0, 1),
    ("B", 0, 0),
    ("B", 1, 1),
])

report = calculator.result()
print(report["tpr_gap"], report["fpr_gap"], report["max_gap"])
```

乱序分片可以使用同一个累加器持续更新，也可以分别累加后合并。

```python
from group_equal_opportunity import GroupEqualOpportunity

left = GroupEqualOpportunity().update(first_shard)
right = GroupEqualOpportunity().update(second_shard)
report = GroupEqualOpportunity().merge(left).merge(right).result()
```

## 输入契约

三元记录是最快的热路径，格式为 `(group, y_true, y_pred)`。`y_true` 和 `y_pred` 必须显式为整数 `0`、`1` 或浮点 `0.0`、`1.0`。布尔值会报错，避免把 `True` 静默当作标签。

```python
("region-a", 1, 1)
```

字典记录支持中英文列名。群组字段识别 `group`、`group_id`、`protected_group`、`群组`、`分组` 等名称。真实类别识别 `y_true`、`actual`、`label`、`真实标签` 等名称。预测字段识别 `y_pred`、`prediction`、`预测标签` 等名称。

```python
{"群组": "A", "真实标签": 1, "预测标签": 0}
```

四元格式 `(group, y_true, y_pred, weight)` 只用于显式权重。权重为 `0` 的记录不计入状态，权重为 `1` 的记录按一条观测处理。大于 `1` 的权重代表重复计权，直接报错。

## 输出契约

`result()` 返回 JSON 安全字典。主要字段如下。

- `record_count`：计入状态的观测数。
- `group_count`：实际出现的有效群组数。
- `groups[]`：每个群组的原始四格计数、正负例总数、TPR、FPR、状态和未定义分母。
- `tpr_gap`、`fpr_gap`、`max_gap`：可计算时为浮点数，缺少可计算分母时为 `null`。
- `gap_status`：每个差距的计算状态。
- `status_counts`：群组状态的数量汇总。

单群报告示例。

```json
{
  "group": "A",
  "counts": {
    "true_negative": 3,
    "false_positive": 1,
    "false_negative": 2,
    "true_positive": 4
  },
  "positive_total": 6,
  "negative_total": 4,
  "support": 10,
  "true_positive_rate": 0.6666666666666666,
  "false_positive_rate": 0.25,
  "status": "ok",
  "undefined_denominators": []
}
```

## 验证

```bash
make test        # 单元测试
make acceptance  # 与独立整批参考逐群核对
make bench       # 200 万条/秒吞吐闸门和状态增长检查
```

当前环境最近一次基准结果写入 `artifacts/benchmark-report.json`。200 万条、20 个群组的三次吞吐约为 464 万、479 万和 473 万条/秒，最低 464 万条/秒。40 片乱序输入约 474 万条/秒，并且完整计数与单次整批更新一致。

## 项目结构

```text
group_equal_opportunity/
  accumulator.py  # 稀疏四格计数、输入校验、分片合并
  records.py      # 标签和群组归一化、字段别名
  metrics.py      # TPR/FPR、显式空分母和差距
  api.py          # 公共类和一次性分析入口
  benchmark.py    # 吞吐与状态规模基准
tests/            # unittest 套件
acceptance.py     # 独立整批参考验收
examples/         # 乱序分片示例
```

## 设计边界

组件不做记录去重。重复的三元记录如果代表重复采样或重复观测，会按两条独立观测进入整数计数。若调用方试图使用权重一次累加多份重复记录，组件按题面要求直接失败。

组件也不会创建没有观测记录的预置群组。空结果中的群组列表为空，差距为 `null`，状态明确为未定义。
