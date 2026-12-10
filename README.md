# 20261211

Repository initialized for 20261211.

## 动态梯度裁剪模块

模块位于 [dynamic_gradient_clipping.py](dynamic_gradient_clipping.py)，只依赖 Python 标准库。输入为按顺序排列的梯度分片，分片可以包含零值、空分片、普通动态范围值、高动态范围值和突发离群点。

### 设计要点

- `DynamicGradientClipper` 是无状态裁剪器，只根据当前步的非零绝对幅值中位数和 MAD 计算阈值，不保存上一步尺度，也不会删除离群值。
- 零范数返回零阈值并输出同长度零梯度。MAD 为零的离散梯度使用当前步中位数作为稳健尺度回退。
- 普通分片使用每元素 4 字节 IEEE float32。直接 float32 转换会非有限化或非零下溢的分片，自动切换为带块尺度的 float32 系数载荷。
- 空分片仍产生固定消息头，零和负零保留为显式元素。解码时校验元素数和有效元素数。
- `sharded_step` 同时运行单机 float64 参考轨迹和分片轨迹。只有相对参数偏差不超过 `1e-6` 且裁剪分支完全一致时，`communication_saving` 才返回非零节省量。

### 运行测试

```bash
python3 -m unittest -v
```

### 运行基准

常规动态范围和突发离群点。

```bash
python3 benchmark.py --elements 50000 --shards 4 --repeats 21
```

加入超出 float32 指数范围的高动态范围元素。

```bash
python3 benchmark.py --elements 50000 --shards 4 --repeats 21 --hdr-positions 16
```

基准把原始路径定义为相同分片中的每元素 8 字节 float64 消息，再执行同样的动态裁剪和参数更新。基准先预热一次，再报告重复运行的最小耗时。
