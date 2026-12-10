# 稳定键值权重多叉队列

本仓库从零实现了一个无外部依赖的 C++20 动态权重队列。它支持按键插入、权重原地修改、同权重稳定 FIFO、批量取出、空队列重复调用，以及批量取出后的剩余元素稳定排序。

## 排序契约

默认总顺序为：

1. 权重较大的成员先取出；
2. 权重相同时，按成功插入的先后序号升序；
3. 键唯一标识一个活动成员。重复插入活动键会被拒绝；`upsert` 会更新已有键的权重和载荷，但保留其原始插入序号。

因此，一次更新只改变该键当前节点的排序位置，不会在堆或哈希表中留下旧权重记录。批量取出总是删除当前顺序的前缀；后续调用从新的堆根继续，剩余成员的相对顺序保持不变。

如果业务定义为小权重优先或同权重按键排序，可在构造时传入：

```cpp
swq::WeightDirection::LowerFirst
swq::TieOrder::Key
```

## 快速使用

```cpp
#include "swq/stable_weight_queue.hpp"

using Queue = swq::StableWeightQueue<std::uint64_t, std::int64_t, std::uint64_t>;

int main() {
    Queue queue;
    queue.reserve(1'000'000);

    queue.insert(/* key */ 1001, /* weight */ 10, /* payload */ 9001);
    queue.insert(1002, 10, 9002);  // 与 1001 同权重，后插入
    queue.update_weight(1001, 20); // 1001 移到队首，旧权重 10 不再存在

    Queue::Record batch[16];
    const std::size_t count = queue.pop_batch(batch, 16);
    for (std::size_t i = 0; i < count; ++i) {
        // batch[i].key / weight / payload / sequence
    }
}
```

`pop_batch` 使用调用方提供的数组，不在热路径中分配结果容器。空队列、空指针或容量为零时返回 `0`，可安全重复调用。

## 构建与验收

要求 `g++` 13 或兼容的 C++20 编译器，不需要第三方库。

```bash
./scripts/run_checks.sh
```

该脚本依次执行：

- `make test`：53 项确定性和随机差分检查；
- `make bench`：三次 500 万调用吞吐和稳态分位延迟；
- `make asan`：AddressSanitizer + UndefinedBehaviorSanitizer；
- `make churn`：20 万轮批量取出后重新插入的长序列压力检查；
- `python3 scripts/check_reports.py`：校验 JSON 报告中的硬门限。

也可以单独运行：

```bash
make test
make bench
make asan
make churn
```

## 本次实测结果

测试环境为 Ubuntu 24.04、AMD Ryzen 7 9700X、g++ 13.3，基准使用 `-O3 -DNDEBUG -march=native`，并通过 `taskset -c 0` 固定到一个 CPU 核。机器上同时运行其他作业时仍得到以下结果。

| 要求 | 门限 | 实测 | 报告 |
| --- | ---: | ---: | --- |
| 吞吐 | ≥ 5,000,000 次操作/秒 | 从 `make clean` 后的三次 500 万调用中位数 `5,715,290`，区间 `5,275,198–5,746,654` | [benchmark-report.json](artifacts/benchmark-report.json) |
| 99 分位响应 | < 8,000 ns | 所有稳态阶段最差 p99 为 `4,120 ns`（16 元素批量调用） | [benchmark-report.json](artifacts/benchmark-report.json) |
| 内存 | ≤ 有效载荷 1.3 倍 | 128 字节内联载荷剖面为 `1.289`；256 字节剖面为 `1.145` | [benchmark-report.json](artifacts/benchmark-report.json) |
| 正确性 | 与稳定参考完全一致 | 53 项检查通过，包含 210,000 步随机交错差分和 100,000 个同权重成员 | [acceptance-report.json](artifacts/acceptance-report.json) |
| Sanitizer | 无内存/UB 错误 | ASan/UBSan 53 项检查及 20 万轮 churn 均通过 | [acceptance-asan.json](artifacts/acceptance-asan.json)、[churn-asan.log](artifacts/logs/churn-asan.log) |
| 长序列容量 | 不随 churn 增长 | 200,000 轮中取出并重新插入 `6,511,844` 个记录，保留内存恒定为 `900,052` 字节 | [churn-check.log](artifacts/logs/churn-check.log) |

延迟明细的 p99 为：插入 `170 ns`、更新 `630 ns`、单元素弹出 `1,220 ns`、16 元素批量调用 `4,120 ns`、空队列弹出 `20 ns`。这些数值来自预热后的固定容量队列；采样期间不发生扩容或哈希重表。

吞吐试验的每个 500 万调用由 100 万次插入、300 万次随机更新和 100 万次单元素弹出组成。插入、更新、弹出之间的随机交错正确性由独立差分程序覆盖，不以基准阶段顺序代替语义测试。

## 内存口径

`allocated_bytes()` 统计队列拥有的并行数组容量和开放寻址哈希表容量，不包含调用方输出缓冲区、分配器元数据或进程运行时基线。128 字节载荷剖面使用 200,000 个活动成员，载荷本身为 `25,600,000` 字节，队列保留存储为 `33,000,028` 字节，比值 `1.289`。

库的 `Payload` 是模板参数。固定索引元数据的字节数不随载荷增大而增长，因此更大的内联载荷会得到更低的开销比例；256 字节剖面的比值为 `1.145`。

## 实现结构与复杂度

核心位于 [stable_weight_queue.hpp](include/swq/stable_weight_queue.hpp)：

- 稳定记录槽保存键和载荷；槽位在弹出后进入空闲链表并复用。
- 四叉堆的排序字段使用连续并行数组，堆位置保存稳定记录 ID。
- 堆交换只更新稳定槽到堆位置的映射，不修改哈希索引。
- 开放寻址哈希表把键映射到稳定记录槽；删除使用线性探测反向移位，不积累墓碑。
- 插入和更新的期望哈希复杂度为 O(1)，堆修复为 O(log n)；批量取出 k 个成员为 O(k log n)。

验证程序位于：

- [acceptance.cpp](src/acceptance.cpp)：内置暴力稳定参考和随机差分；
- [benchmark.cpp](src/benchmark.cpp)：吞吐、分位延迟和内存报告；
- [churn_stress.cpp](src/churn_stress.cpp)：长期插入/批量取出 churn 与最终顺序检查；
- [check_reports.py](scripts/check_reports.py)：报告门限校验。

## 关键失败模式的覆盖

- 顺序改变：每次批量弹出后比较完整 `snapshot()`，而不只是比较本次返回值。
- 记录重复：严格插入拒绝活动键；差分程序同时验证成功/失败返回值和参考状态。
- 更新遗失：随机更新后比较键、权重、载荷和插入序号；旧权重节点不存在第二个堆项。
- 同权重随机换位：排序键包含唯一单调插入序号，堆比较和参考排序使用同一规则。
- 容量超预算：churn 检查断言 20 万轮后 `allocated_bytes()` 与初始值完全相同。
- 空队列和重复调用：覆盖空队列弹出、空输出指针、零容量、排空后连续弹出。
