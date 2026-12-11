# 批量模幂计算器（Rust）

在空 Rust 项目中交付的批量模幂计算功能：对一批 `base^exponent mod modulus`
请求进行任意精度（大整数）计算，结果与 Python 高精度参考 `pow(b, e, m)`
完全一致，并对溢出、零模、不可逆三类失败给出独立、整请求级别的错误。

## 功能与语义

- **任意精度**：基于 `num-bigint`，无固定位宽截断、无概率算法、无尾位丢失；
  每次乘法后立即取模，中间值不会超过约 `modulus^2`。
- **零指数**：`b^0 ≡ 1 (mod m)`；`m = 1` 时为 `0`；负号零（`-0`）等同 `0`，
  不会触发不可逆错误。
- **负指数**：先经扩展欧几里得算法求模逆，再做正指数模幂；逆不存在时整条失败。
- **负模数**：按 `|modulus|` 归一化，返回 `0..|m|` 的规范非负余数（与 Python
  带符号余数数学等价，仅表示形式不同）。
- **三类失败，整条失败、无部分结果**：
  - `OVERFLOW`：操作数位长超过配置上限（`src/limit.rs`），错误带字段名、实际位长、上限；
  - `ZERO_MODULUS`：模数为零，取模无定义；
  - `NOT_INVERTIBLE`：负指数但底数不可逆，错误携带 `gcd(base, modulus)`。
  失败请求只产生 `Entry::Err`，绝不附带任何值；同批其他请求照常执行。

## 状态隔离

- 缓存键由**归一化后的底数余数、带符号指数、模数绝对值**组成
  （`src/model.rs` 的 `CacheKey`），不同模数永不碰撞。
- 仅有成功结果入缓存；失败不缓存、不污染后续请求。
- 引擎的临时工作集（`Scratch`）在每个请求前后复位，连续切换模数不会串状态；
  也可调用 `clear_cache()` 显式清空。

## 性能与资源保证

- 右到左**二进制模幂**，复杂度 `O(log |e|)`，而非朴素逐次乘法的 `O(|e|)`；
  重复请求由有界缓存直接命中、零算术。
- 12 倍吞吐以**确定性的模运算计数**断言（不依赖墙钟，避免 CI 抖动），见
  `tests/performance.rs`；实测工作项加速约数千倍、墙钟约百倍以上，可运行
  `cargo run --release --example bench` 复现。
- 缓存之外的常驻资源为「输出槽 `n` + 固定 4 个 scratch 缓冲」，即 `n + 4`，
  对 `n >= 9` 的批次严格满足 `n + 4 < 1.5n`。该约束同时由引擎计量
  （`ResourceAccount`）和自定义全局分配器（`tests/allocation.rs`）双重验证。
  注：`n = 1` 时任何含正数个复用缓冲的实现都不可能满足 `< 1.5n`，故该指标针对
  实际规模批次。

## 目录结构

- `src/error.rs`：三类错误类型与稳定错误码。
- `src/limit.rs`：位长上限与溢出判定。
- `src/model.rs`：`Request`、`CacheKey`、`Entry`、`BatchReport`。
- `src/cache.rs`：有界、只存成功结果的缓存。
- `src/core.rs`：二进制模幂、模逆、gcd、可复用 scratch 与运算计数。
- `src/engine.rs`：归一化、缓存查询、批处理、资源计量、朴素基线。
- `src/lib.rs` / `src/main.rs`：库 API 与命令行入口（含文本解析）。
- `tests/`：参考一致性、错误与边界、状态隔离、性能/资源、堆分配、CLI 测试。
- `tests/reference_vectors.json`：由 Python 高精度参考生成的 45 条向量。

## 命令行用法

每行一个请求，空白分隔的三个十进制整数 `base exponent modulus`：

```bash
cargo run --release -- 100000 < requests.txt
# 参数为可选缓存容量；输出每行一个结果，顺序与输入一致：
#   OK <residue>
#   ERR <OVERFLOW|ZERO_MODULUS|NOT_INVERTIBLE> <detail>
```

请求级失败是正常计算结果，进程仍以 0 退出；只有输入无法解析等用法错误才非零退出。

## 库用法

```rust
use batch_modpow::{BatchEngine, Limits, Request};

let mut engine = BatchEngine::new(Limits::default(), 10_000);
let reqs = vec![
    Request::new(3.into(), (-1).into(), 11.into()),
    Request::new(2.into(), 10.into(), 0.into()), // 零模，整条失败
];
let (entries, report) = engine.run_batch(&reqs);
```

## 测试与基准

```bash
cargo test                       # 全部测试（debug + 建议再跑 --release）
cargo test --release
cargo clippy --all-targets       # 静态检查，零告警
cargo run --release --example bench
```
