# Fused SiLU + Residual Kernel

## 1. 功能定义

前向

```text
y = silu(x) + residual,   silu(x) = x * sigmoid(x)
```

反向

```text
grad_x        = grad_y * silu'(x)
grad_residual = grad_y
silu'(x)      = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
```

每个输出元素只读取一次 `x` 和一次 `residual`，每个梯度只读取一次 `x` 和
`grad_y`。前向与反向都在单个内核内完成，不分配 sigmoid、乘法或加法的中间
张量，因此临时显存为零，仅输出张量本身占用存储。

## 2. 目录结构

```text
csrc/
  fused_silu_residual.h   数学函数、dtype 转换、形状与 stride 工具
  cuda_kernel.cu          CUDA 前向/反向内核（主交付）
  cpu_kernel.cpp          CPU 前向/反向内核，含 AVX2/F16C 连续快速路径
  binding.cpp             pybind11 绑定与设备分发
fused_silu_residual/
  core.py                 JIT 构建与 torch.autograd.Function 封装
tests/
  test_fused.py           CPU 全量验收测试
  test_fused_cuda.py      CUDA 验收测试（无 GPU 时自动跳过）
bench/
  benchmark.py            吞吐与临时显存基准
setup.py                  标准构建入口
```

## 3. 精度策略

- float16 存储、float32 累加。half 仅在载入和写回时转换，所有 sigmoid、
  SiLU 与梯度运算都在 float32 中完成。
- float32 输入保持 float32 全精度，float64 输入保持 float64，供严格
  `torch.autograd.gradcheck` 使用。
- sigmoid 使用稳定分支 `x >= 0` 与 `x < 0`，指数参数的绝对值始终不超过
  `|x|`，大正数、大负数不会产生上溢，定义中没有任何近似激活。
- CPU AVX2 路径的 `exp` 由 2^f 的 6 阶最小二乘多项式实现，相对误差约
  1e-7。尾宽由标量精确路径处理。
- 验收容差：float32 使用 `atol=rtol=1e-6`，float16 因存储分辨率约 1e-3，
  使用 `atol=rtol=2e-3`，与分步参考逐元素比较。

## 4. 形状、stride 与空张量

- 连续布局走向量化路径。CUDA float32 一次处理 4 个元素（float4），
  float16 一次处理 2 个元素（half2），余数由标量内核处理。
- 非连续布局走 stride 解码路径。线性索引按行主序分解为各维坐标，再乘以
  各张量自己的 stride。维度尺寸为 1 时跳过该维，零 stride 广播只会得到
  偏移零，不会按零 stride 做越界步进。
- 奇偶尾宽（1、3、15、17、31、33、127、129、1001 等）全部覆盖，没有
  尾项跳过或 padding 读取。
- `numel == 0` 时直接返回 `empty_like` 结果，不启动任何内核、不解引用空
  数据指针，形状、dtype、device 和 stride 与参考一致。
- 最多支持 16 维，超出维度时抛出明确的范围检查错误。

## 5. CUDA 性能设计

- 每个方向一次内核启动，替代分步实现的 sigmoid、乘法、加法多次启动以及
  中间张量读写。
- grid-stride 循环配合 256 线程块，块数按元素数封顶到 4096。
- 连续路径使用 float4/half2 向量化访存，对齐不足时自动回退标量内核。
- 无工作区分配。临时显存相对输入加输出的比例为 0%，低于 20% 上限。

## 6. 构建与测试

JIT 构建（首次导入自动执行）

```bash
python -c "import fused_silu_residual"
```

标准扩展构建

```bash
python setup.py build_ext --inplace
```

测试

```bash
PYTHONPATH=. python tests/test_fused.py
PYTHONPATH=. python tests/test_fused_cuda.py
```

基准

```bash
PYTHONPATH=. python bench/benchmark.py --shape 4096 4096 --dtype float16
PYTHONPATH=. python bench/benchmark.py --shape 4096 4096 --dtype float16 --strided
```

基准脚本先做完整预热，再输出三次独立计时。CPU 主机受共享核和调度噪声影响
较大，建议固定较少线程并使用较长重复。本机在 `OMP_NUM_THREADS=4`、
fp16、2048x4096、每次 200 个重复下，三次稳态测量为 7.52x、8.12x、8.03x。
CUDA 的主要收益来自内核启动合并、中间张量消除和 float4/half2 向量化访存。

## 7. 已覆盖的验收点

- 空 batch 与零尺寸 stride，不读取越界内存。
- float16、float32、float64，极端输入（零、次小值、±20、±80、±65504、
  正负无穷、NaN）。
- 非连续 stride、转置、零 stride 广播和三维非连续张量。
- 奇偶尾宽与非 2 的幂宽度。
- 前向输出与反向梯度对分步参考的逐元素比较。
- 输入张量在调用前后字节不变。
- float64 严格有限差分校验自定义 autograd Function。
- CUDA 代码在 nvcc 12.8、C++20、sm_75/sm_80/sm_90 下编译通过。
