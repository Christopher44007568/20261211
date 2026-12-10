# exposure-audit — 推荐曝光偏差审计统计组件

`exposure-audit` 是一个零第三方运行时依赖的 Python 统计组件，用于从推荐请求位置槽位和曝光反馈流中计算各位置曝光率、倾向权重和位置偏差校正指标。组件支持事件时间滑窗、延迟到达、重复事件幂等、空曝光状态、零倾向权重状态，以及与 Decimal 高精度整批参考的逐字段对拍。

## 快速开始

```bash
bash run_all_tests.sh
python3 examples/quickstart.py
python3 -m exposure_audit.benchmark --records 2000000 --positions 64 --repeats 5
```

`run_all_tests.sh` 会编译检查、运行 10 个 unittest 方法，并执行 `acceptance.py` 的 168 项检查。验收报告写入 `artifacts/acceptance-report.json`。

## 最小 API

```python
from exposure_audit import AuditConfig, AuditEvent, ExposureAuditor

events = [
    AuditEvent(position=1, timestamp_ms=0, exposed=True, label=1.0, event_id="e1"),
    AuditEvent(position=1, timestamp_ms=100, exposed=False, label=0.0, event_id="e2"),
    AuditEvent(position=2, timestamp_ms=0, exposed=True, label=0.0, event_id="e3"),
]

auditor = ExposureAuditor(AuditConfig(window_ms=10_000, slide_ms=5_000))
auditor.update_many(events)
report = auditor.report_window(start_ms=0, window_ms=10_000)

print(report.status)
print(report.positions[1].observed_exposure_rate)
print(report.positions[1].propensity_weight)
print(report.ips_corrected_metric)
```

输入也可以是字典或元组。字典支持 `position/pos/rank`、`timestamp_ms/time_ms/ts_ms` 或 `timestamp/time/ts`、`exposed/is_exposed/shown/displayed`、`label/click/clicked/outcome/y`、`event_id/id`、`request_id/req_id`、`item_id/doc_id/candidate_id` 等别名。秒级时间戳使用 `AuditConfig(time_unit="s")`。

元组规范顺序为：

```text
(position, timestamp_ms, exposed, label, event_id, request_id, item_id)
```

## 统计口径

一个事件表示一个“请求—位置”槽位。`exposed=False` 的记录表示该位置有候选机会但没有实际展示；它进入位置机会分母，但不会作为负样本或反馈结果进入标签和指标。`exposed=True` 的记录才是曝光事件。

对窗口 `W` 和位置 `p`，定义：

```text
O_p = 唯一请求位置槽位数
E_p = 唯一曝光数
C_p = 已完成结果标签之和（二值点击时即点击数）
r_p = E_p / O_p
π_p = r_p（估计倾向概率）
w_p = 1 / π_p = O_p / E_p
raw_ctr = Σ C_p / Σ E_p
IPS = Σ_p C_p * w_p / Σ_p O_p
self_normalized_IPS = Σ_p C_p * w_p / Σ_p E_p * w_p
```

在默认估计模式下，`Σ_p E_p w_p = Σ_p O_p`，所以 IPS 与自归一化 IPS 相同。IPS 按位置曝光概率的逆权重加权，避免高曝光位置主导原始 CTR。

也可以通过 `AuditConfig(weight_source="propensity", propensities={1: 0.8})` 提供外部倾向概率，或通过 `weight_source="weight", weights={1: 1.25}` 直接提供校正权重。

## 重复请求与幂等

去重身份优先使用 `event_id`。没有 `event_id` 时使用 `(request_id, position, item_id)`；两者都没有时使用规范化事件字段。重复更新只增加 `duplicate_events`，不会再次增加机会、曝光、标签或权重。

`update()` 返回 `True` 表示事件已计入，返回 `False` 表示命中重复身份。固定种子随机对拍覆盖了重复行、重复对象、乱序和分片切分；相同输入在相同配置下生成的报告 JSON 完全一致。

## 时间滑窗与延迟汇总

组件使用对齐的时间桶维护每个位置的计数。默认桶宽为 `gcd(window_ms, slide_ms)`，因此窗口起点和终点都落在桶边界上，窗口求和与半开区间 `[start_ms, end_ms)` 的整批参考严格对应。

```python
from exposure_audit import sliding_window_starts

starts = sliding_window_starts(
    first_timestamp_ms=0,
    last_timestamp_ms=14_999,
    window_ms=10_000,
    slide_ms=5_000,
)
for start in starts:
    window_report = auditor.report_window(start, window_ms=10_000)
```

迟到事件可以继续调用 `update()` 写入对应事件时间桶，随后重新请求同一窗口。验收测试验证了 `t=4000` 的延迟事件只改变 `[0, 10000)` 窗口，不改变 `[5000, 15000)` 窗口。

## 明确状态

空曝光、零倾向和零权重是不同状态，不会互相替代：

| 状态码 | 触发条件 | 报告行为 |
| --- | --- | --- |
| `ok` | 位置有机会和曝光，权重可计算，标签完整 | 返回曝光率、权重和校正指标 |
| `empty_exposure` | 位置有 `O_p > 0` 但 `E_p = 0` | `observed_exposure_rate=0`，倾向权重为 `null`，不把未展示项计为负样本 |
| `zero_propensity` | 外部倾向概率精确为 `0` | 保留观测曝光率，`propensity=0`，逆权重为 `null` |
| `zero_propensity_weight` | 外部校正权重精确为 `0` | 返回 `propensity_weight=0.0`，该位置加权贡献为 0 |
| `missing_outcome` | 曝光事件缺少结果标签且配置要求完整标签 | 不把 `null` 当成 0，主校正指标返回 `null` |
| `no_opportunity` | 显式声明的位置在窗口内没有槽位事件 | 与“有机会但零曝光”区分 |
| `partial_empty_exposure` | 部分位置空曝光，其他位置可计算 | 主指标为 `null`，同时给出可计算位置的部分指标 |

窗口报告还包含 `empty_positions` 和 `zero_weight_positions` 列表，便于审计下游直接定位状态。

## 高精度参考与验证

[`exposure_audit/reference.py`](exposure_audit/reference.py) 使用 60 位精度 `Decimal` 实现独立整批参考，不共享流式聚合公式。[`acceptance.py`](acceptance.py) 使用固定种子生成 160 组随机窗口矩阵，覆盖不同窗口/步长、位置数、曝光率、缺失标签、重复事件、估计/外部倾向/直接权重和零值状态，并逐窗口、逐位置比较状态、计数、曝光率、权重和校正指标。

本次环境复跑结果：

- `python3 -m unittest discover -s tests`：10/10 通过。
- `python3 acceptance.py`：168/168 检查通过。
- 200 万唯一事件加 20 万次重复重放、64 个位置、5 轮验收基准中位约 `3.09M updates/s`（本轮五轮区间约 `2.75M–3.97M`），高于 `2.0M updates/s` 闸门。共享机器负载会使不同复跑数值波动，验收以五轮中位数和退出码为准；`artifacts/acceptance-report.json` 保存最近一次完整结果。
- 50,000 个事件重放一次后，接受事件数仍为 50,000，重复计数为 50,000，活跃位置数保持 32。

性能数字来自当前共享 WSL2 环境和多轮中位数；机器负载会造成波动，因此验收以中位数和退出码作为闸门。

## 目录

```text
exposure_audit/model.py       事件、配置、状态和报告数据模型
exposure_audit/stream.py      流式去重、时间桶、滑窗聚合和报告
exposure_audit/reference.py   Decimal 高精度整批参考
exposure_audit/benchmark.py   确定性 200 万更新吞吐基准
tests/test_exposure_audit.py  10 个 unittest 场景
acceptance.py                 168 项随机对拍、硬边界和性能验收
examples/quickstart.py        最小可运行示例
run_all_tests.sh              编译、单元测试和验收一键入口
artifacts/                    测试日志、验收报告和基准结果
```
