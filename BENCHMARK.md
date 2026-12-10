# 性能基准

基准工作负载是对形状 `(4096, 1024)` 的 token 激活执行形状保持的前馈块
`Linear(1024, 4096) -> GELU -> Linear(4096, 1024)`。稀疏路径通过确定性
top-k 选择 1638 个 token，把它们聚合成紧凑批次送入同一个前馈块，再把结果
scatter 回原始 token 索引。

## 目标与实测

| 指标 | 目标 | 实测（8 线程, CPU） |
| --- | --- | --- |
| 稀疏路径加速比 | 不低于 1.8x | 2.462x |
| 工作资源比例 | 不高于完整激活的 60% | 39.99% |

中位时延来自 10 次预热和 30 次计时，原始 JSON 保存在
[results.json](benchmarks/results.json)。选择、gather 与 scatter 的独立中位
开销为 0.53 ms，而完整前馈块的中位时延约为 145.25 ms，因此稀疏计算减少量
没有被索引操作抵消。

## 线程扩展性

同一负载在 1、4、16 线程下分别测得约 2.51x、2.61x、2.35x 的加速比，均高于
1.8x 目标。工作比例只由 `k / token 数`决定，与线程数无关。

## 复现

```bash
python benchmarks/benchmark_sparse.py --threads 8
```

可调参数包括 `--tokens`、`--features`、`--hidden`、`--k`、`--repeats` 和
`--warmup`。
