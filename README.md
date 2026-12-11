# dynamic-pointset

零依赖 Rust 动态二维点集，支持稳定的点编号、插入、删除、移动以及半开矩形范围查询。

```rust
use dynamic_pointset::{DynamicPointSet, Rect};

let mut set = DynamicPointSet::new();
let a = set.insert(1.0, 2.0);
let b = set.insert(1.0, 2.0); // 重复坐标，身份独立

let hit = Rect::new(1.0, 2.0, 2.0, 3.0); // [1, 2) x [2, 3)
assert_eq!(set.query(hit), vec![a, b]);

assert!(set.remove(a));
assert_eq!(set.query(hit), vec![b]);
```

## 语义

- `Rect { min_x, min_y, max_x, max_y }` 表示 `[min_x, max_x) x [min_y, max_y)`：
  下边界包含，上边界不包含。
- `Rect::new` / `Rect::half_open` 保留调用者给出的边界；`max <= min` 为空矩形。
- `query`、`query_rect`、`query_rectangle`、`range_query` 返回**按点编号升序**的
  `Vec<PointId>`。该顺序与把当前全部点过滤后按 id 排序的结果完全一致。
- 每次 `insert` 返回新的稳定 id；删除后 id 永不复用。`insert_with_id` 可指定 id，
  重复 id 返回 `false`。
- `update(id, x, y)` 只移动指定身份，返回 `false` 时状态完全不变。
- 无命中查询不写任何缓存、游标或统计状态，因此不会影响后续插入、删除或更新。
- 重复坐标是不同点；删除或移动其中一个不会影响其他点。
- `+inf` 坐标不被 `Rect::all()` 命中；`-inf` 可被包含。NaN 点可存储但永不命中。

## API 摘要

```rust
let mut set = DynamicPointSet::with_capacity(100_000);
let id = set.insert(x, y);
set.insert_with_id(42, x, y);
set.update(id, nx, ny);
set.remove(id);

let ids = set.query(rect);
set.query_into(rect, &mut ids); // 复用结果缓冲区
let count = set.count(rect);
let point = set.get(id);
let sorted = set.snapshot();    // Vec<(PointId, Point)>
```

## 实现

- 稳定槽位保存 `{id, x, y}`，删除槽位由 free-list 复用，但外部 id 不复用。
- x 分块按 `(x, id)` 排序，每块另有 `(y, id)` 顺序索引。查询先在 x 维定位区块，
  完整覆盖的区块用 y 索引二分，边缘区块直接扫描。
- 独立 id 分块按 id 排序，用于 O(log blocks + log block) 定位、删除和最终规范排序。
- 每块目标大小为 512，插入超限时分块，删除过小时与邻块合并。
- 大结果集通过 id 分块和位图恢复升序，接近全量时走包围盒快速路径；普通结果直接排序。
- 大量删除后自动 compact；`compact()` 和 `shrink_to_fit()` 也可显式调用。
- `storage_bytes()` 计量点槽位、x/y/id 索引及块元数据；`point_data_bytes()`
  为当前活跃点的 `{id, x, y}` 载荷大小。

## 验证

```bash
cargo test
cargo test --release
cargo clippy --all-targets -- -D warnings
cargo run --release --bin pointset-bench -- 100000 20000
```

- `tests/correctness.rs`：空集、半开边界、重复坐标、删除、移动、极远/无穷查询、
  指定 id、compact、无命中查询隔离。
- `tests/differential.rs`：数千次随机插入/删除/移动/查询与 `BTreeMap` 全量过滤逐条
  比较；交错操作下重复查询结果完全一致，已删除 id 永不再出现。
- `tests/resources.rs`：1 千、1 万、10 万点在 2 倍点载荷以内；大量删除后自动 compact。
- `tests/performance.rs`：release 模式下 10 万点、5000 次随机矩形查询，断言 p99
  低于 250 微秒；本机实测约 88 微秒。

性能数字随机器、查询面积和结果集大小变化；`pointset-bench` 会分别输出 tiny、
medium、large、all 四类结果集的 p50/p99/p99.9。
