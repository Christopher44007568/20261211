# hardbox-mining

面向目标检测训练批的确定性困难框筛选器。训练批完成后一次性挖掘困难框；
不再做随机负样本重采样，也不会为了速度降低 IoU 门槛。

实现只依赖 Python 标准库，要求 Python 3.10+。

## 核心契约

- 候选身份按 `batch.images` 顺序、每张图的 `candidates` 顺序展平为全局索引。
- 候选与 GT 必须同类别，并使用配置中的 `positive_iou` 做一对一匹配。
- 匹配按“极小目标优先、面积升序、GT 序号”处理，避免普通目标或未标注图抢走小目标锚点。
- 所有匹配成功的正样本都会被保留；困难负样本只使用剩余名额。
- 负样本按 `BCEWithLogits(logit, 0)` 从大到小排序，平局按分数、全局索引确定。
- 重复/强重叠候选只抑制负样本；不同 GT 的合法重叠正样本都保留。
- 最终 `selected`、`matches`、`loss`、`gradient` 全部按全局候选索引排序。
- 全流程无随机数，同一输入重复运行结果逐位相同。

## 快速开始

```bash
python3 -m hardbox examples/batch.json --check-parity
python3 -m unittest discover -s tests -v
python3 -m hardbox.benchmark --strict
```

`--check-parity` 会同时运行集中式参考实现和稀疏扫描实现；只要索引、匹配、
损失或梯度任一字段不同就以非零状态退出。

## JSON 输入

```json
{
  "config": {
    "positive_iou": 0.5,
    "duplicate_iou": 0.95,
    "tiny_area": 1024,
    "negative_ratio": 3,
    "max_negatives_per_image": null,
    "box_loss_weight": 1.0
  },
  "images": [
    {
      "image_id": "image-0",
      "candidates": [
        {"box": [10, 10, 20, 20], "logit": 2.0, "class_id": 0}
      ],
      "ground_truths": [
        {"box": [10, 10, 21, 21], "class_id": 0}
      ]
    },
    {
      "image_id": "unlabeled-0",
      "candidates": [
        {"box": [0, 0, 500, 500], "logit": 5.0, "class_id": 0}
      ],
      "ground_truths": []
    }
  ]
}
```

`box` 使用 `[x1, y1, x2, y2]`。`tiny_area = 1024` 表示面积不超过
`1024` 的 GT 属于极小目标，会先参与匹配。

## Python API

```python
from hardbox import (
    Box, Candidate, GroundTruth, ImageRecord, MiningConfig,
    TrainingBatch, HardBoxMiner, ExhaustivePairFilter,
)

batch = TrainingBatch((
    ImageRecord(
        "image-0",
        (Candidate(Box(10, 10, 20, 20), logit=2.0),),
        (GroundTruth(Box(10, 10, 21, 21)),),
    ),
))

config = MiningConfig(negative_ratio=3)
fast = HardBoxMiner(config).mine(batch)
reference = HardBoxMiner(config, ExhaustivePairFilter()).mine(batch)

assert fast.selected == reference.selected
assert fast.matches == reference.matches
assert fast.losses == reference.losses
assert fast.grad_logits == reference.grad_logits
assert fast.grad_boxes == reference.grad_boxes
```

主要输出字段：

- `selected_indices`: 最终保留的全局候选索引。
- `selected`: 每个候选的图索引、局部索引、匹配 GT、IoU 和小目标标记。
- `matches`: 一对一的候选/GT 匹配。
- `losses` / `classification_losses` / `box_losses`: 总损失及分量。
- `grad_logits` / `grad_boxes`: 对应的局部解析梯度。
- `suppressed_indices`: 因重复或强重叠被抑制的负样本。
- `stats`: 扫描次数、引擎名及选择计数。

## 精确加速

`ExhaustivePairFilter` 是集中式参考路径，逐候选、逐 GT 比较。

`SweepPairFilter` 先按 `x1` 排序并维护活动区间。两个 x 区间不相交的框
IoU 必为零，因此可以被证明安全地跳过。它只跳过不可能达到调用者阈值的
配对，不使用近似 IoU、不降低 `positive_iou`、不改变匹配和选择规则。

两条路径共享匹配、排序、重复抑制、损失与梯度代码，所以最终身份完全一致。
`stats.scanned_pair_count` 会因引擎不同而不同，这是性能诊断字段，不属于
身份契约。

## 性能验收

```bash
python3 -m hardbox.benchmark --candidates 3000 --ground-truths 300 --strict
```

当前工作区一次代表性结果：

| 指标 | 结果 |
| --- | ---: |
| 全比较 IoU 次数 | 900,000 |
| 稀疏扫描 IoU 次数 | 5,420 |
| 加速比 | 约 14.5x |
| 稀疏扫描峰值附加内存 | 约 344 KiB |
| 全配对信息基线 | 7,200,000 B |
| 内存比例 | 约 4.9% |

`memory_ratio` 定义为稀疏扫描的 `tracemalloc` 峰值附加内存除以
`candidate_count * ground_truth_count * 8` 的全配对 float64 信息量。
验收要求为加速至少 `2x`、该比例小于 `30%`，并且两条路径命中的配对集合
完全相同。测试同时断言最终索引、匹配、损失和梯度逐字段相同，而不是只比较
平均损失。

## 策略与边界

- `negative_ratio` 的名额按 `floor(ratio * max(1, positive_count))` 计算。
- `max_negatives_per_image` 可限制单图负样本数；默认不限制。
- 正样本不占负样本名额，也不会被未标注图的高分负样本挤出。
- 重复抑制只作用于负样本；若两个正样本匹配不同 GT，则强重叠也保留。
- 一维扫描在全部框完全重叠的极端批次上仍会退化为二次复杂度，但输出身份
  不受影响；随机或通常稀疏的检测候选会获得显著加速。
- 梯度是分类 logit 和框坐标的局部解析梯度；本库不持有模型参数，也不执行
  反向图传播。
