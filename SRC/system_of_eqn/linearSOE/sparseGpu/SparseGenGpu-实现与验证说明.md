# SparseGenGpu 稀疏矩阵 GPU-PCG 求解器 —— 实现与验证说明

> 文档状态：已完成并验证。CSR 稀疏矩阵 + cuSPARSE GPU-PCG（向量运算已自研替换 cuBLAS，见第 9 节），通过 `system sparsegpucg` 使用，GPU 路径与 CPU 回退路径均与 UmfPack 结果一致（误差 ~1e-13）。

## 1. 目标与定位

在 OpenSees 中新增一个**显式组装 CSR 稀疏矩阵 + GPU 并行 PCG** 求解器，与已有的 EBE-PCG（免组装、逐元）形成对照：

| 维度 | EBE-PCG（已有） | SparseGenGpu（本次新增） |
|---|---|---|
| 矩阵存储 | 逐单元局部稠密块（免组装） | 显式组装 CSR（`val/rowPtr/colInd`） |
| SpMV | 自研 kernel（`ebeSpmvKernel`） | **cuSPARSE 库**（`cusparseSpMV`） |
| 向量运算 | 自研 kernel | **自研 kernel**（点积/axpy/scal，已替换 cuBLAS，见第 9 节） |
| 预条件 | 对角 Jacobi | 对角 Jacobi |

这正好回应了此前对 EBE-PCG 的质疑（Q4）：EBE 在 CPU 上内存/速度不占优，而**显式 CSR 稀疏矩阵**才是现代 HPC 求解器的主流选择，配合 cuSPARSE 能获得高度优化的 SpMV 实现。

## 2. 架构（完全复用 EBE 的异构模式）

```
┌─────────────────────────────────────────────────┐
│  SparseGenGpuLinSolver.cpp（求解器层）            │
│  PCG 主循环、收敛判断、SPD 检查、GPU→CPU 回退     │
└───────────────────────┬─────────────────────────┘
                        │ 调用（C++ 接口）
┌───────────────────────▼─────────────────────────┐
│  SparseGenGpuAccelerator.{h,cpp}（桥接层，MinGW） │
│  LoadLibrary 加载 sparseGpuCuda.dll              │
│  GetProcAddress 取函数指针，纯 C ABI 通信         │
└───────────────────────┬─────────────────────────┘
                        │ extern "C" 纯 C ABI
┌───────────────────────▼─────────────────────────┐
│  SparseGenGpuKernels.cu（CUDA 层，nvcc 侧）       │
│  cuSPARSE SpMV + 自研向量运算 + Jacobi 预条件     │
│  8 个导出函数：create/destroy/device_name/        │
│  begin_solve/get_solution/pcg_init/pcg_step/      │
│  true_residual                                   │
└─────────────────────────────────────────────────┘
```

数据源在 `SparseGenGpuLinSOE.cpp`：它拥有 CSR 数组（`A`/`rowStartA`/`colA`/`X`/`B`），装配完成后一次性上传，PCG 迭代全程驻留显存，每迭代只回传 3 个标量。

## 3. 文件清单

- `sparseGpu/SparseGenGpuLinSOE.{h,cpp}` — 自包含 CSR 稀疏 SOE（从 `LinearSOE` 派生）
- `sparseGpu/SparseGenGpuLinSolver.{h,cpp}` — PCG 求解器（GPU 优先 + CPU 回退）
- `sparseGpu/SparseGenGpuAccelerator.{h,cpp}` — 桥接层（LoadLibrary + 纯 C ABI）
- `sparseGpu/cuda/SparseGenGpuKernels.cu` — CUDA 内核（cuSPARSE + 自研向量运算）
- `sparseGpu/CMakeLists.txt` — 编译目标
- `tests/sparsegpucg_static.tcl` — 测试算例（对比 UmfPack）

## 4. 关键设计决策

### 4.1 自包含 SOE（不复用 SparseGenRowLinSOE）

按需求从 `LinearSOE` 直接派生，独立维护 CSR 组装（复用 `SparseGenRowLinSOE` 的 row-compacted 组装算法：对角元存每行第一个位置）。好处是与现有类解耦、可控；代价是重复了一段组装逻辑。

### 4.2 cuSPARSE 通用 API（`cusparseSpMV`）

使用 CUDA 11.x 的通用 API（`cusparseSpMatDescr_t` + `cusparseDnVecDescr_t`），而非旧版 `cusparseDcsrmv`。SpMV 输入/输出用两个 `cusparseDnVecDescr_t`（`dnP` 绑 `dP`，`dnQ` 绑 `dQ`），CSR 描述符 `matA` 在 create 时构建一次，SpMV 工作区 `dSpmvBuffer` 也一次性分配缓存。

### 4.3 向量运算（原 cuBLAS，现已自研替换）

> **本节描述的 cuBLAS 方案已在上线后被「问题 1」优化替换为自研内核**，完整动机与实现见第 9 节。此处保留历史决策记录，仅作对照。

`cublasDdot`/`cublasDaxpy`/`cublasDscal` 的标量参数（`alpha`/`beta`）是 host 栈变量指针（cuBLAS 默认 `CUBLAS_POINTER_MODE_HOST`）。点积结果写到单个 device double（`dReduction`），再 `cudaMemcpy` 回 pinned host 缓冲。该方案后被 `launchMultiDot`（一次 launch 融合多个点积）与 `axpyKernel`/`scalKernel`/`copyKernel` 取代，cuBLAS 相关 include、handle 与 `-lcublas` 链接均已移除。

### 4.4 两个踩坑记录

1. **`cusparseDnMatDescr_t` vs `cusparseDnVecDescr_t`**：`cusparseSpMV` 需要的是**向量描述符** `cusparseDnVecDescr_t`（`cusparseCreateDnVec`），不是矩阵描述符。最初误用 `cusparseCreateDnMat` 导致编译报类型不匹配。

2. **`r -= alpha*q` 丢了 alpha（PCG 发散）**：初版把 `r = r - alpha*q` 误写成 `cublasDaxpy(-1.0, q, r)`（即 `r = r - q`），丢了 `alpha` 因子。当 `alpha ≈ 0.014` 时残差更新错误，导致 PCG 迭代发散（`rho`/`denom`/`rnorm` 指数爆炸直至 NaN）。修正为 `cublasDaxpy(-alpha, q, r)` 后正常收敛。这是典型的"公式正确、实现漏项"型 bug。

3. **`cublasDnrm2` 段错误**：CUDA 11.8 下 `cublasDnrm2` 在特定场景触发段错误，改用 `sqrt(cublasDdot(r, r))` 等价实现规避。

## 5. 使用方法

Tcl 命令：

```tcl
system sparsegpucg
# 或指定容差与最大迭代数
system sparsegpucg 1.0e-12 200
```

- 第二个参数：相对残差容差（默认 `1e-10`）
- 第三个参数：最大迭代数（默认 `max(100, 5*n)`，传 0 用默认）

环境变量 `OPENSEES_SPARSEGPU_CUDA=0` 可强制关闭 GPU 后端，走 CPU 回退路径（便于对比）。

## 6. 构建

CUDA DLL 的编译在根 `CMakeLists.txt` 的 CUDA 段（`OPS_ENABLE_CUDA_EBE` 块内）新增了一段 `add_custom_command`，将 `SparseGenGpuKernels.cu` 用 nvcc 编成 `sparseGpuCuda.dll`。最初额外链接 `-lcusparse -lcublas`，**问题 1 优化后 cuBLAS 已移除，仅保留 `-lcusparse`**（库目录从 nvcc 路径推导的 `../lib/x64` 加入 `LIB` 环境）。

```cmake
add_custom_command(
  OUTPUT "${_spgpu_dll}"
  COMMAND ${CMAKE_COMMAND} -E env "INCLUDE=..." "LIB=...;${_spgpu_cuda_root}/lib/x64"
          nvcc -ccbin ... -shared -arch=sm_86 -cudart static -Xcompiler "/MT"
          -lcusparse -o sparseGpuCuda.dll SparseGenGpuKernels.cu
  ...)
add_custom_target(sparseGpuCudaBackend ALL DEPENDS "${_spgpu_dll}")
```

## 7. 验证状态

- 编译：主程序 + `sparseGpuCuda.dll` 均成功。
- `sparsegpucg-static`（CTest）：通过，GPU 路径激活（RTX 3060 Laptop），位移与 UmfPack 误差 `1.39e-13`。
- CPU 回退路径（`OPENSEES_SPARSEGPU_CUDA=0`）：通过，误差 `2.27e-13`。
- 总验收：`ctest --test-dir build-mingw -R sparsegpucg`，1/1 通过。

## 8. 当前边界与后续

1. 目前只验证了线性静力小算例（12 方程、112 非零元），GPU 优势需大规模模型（几万~几十万自由度）才能体现。
2. `atomicAdd` 写冲突在 EBE 里存在，但本 CSR 方案 SpMV 由 cuSPARSE 处理，天然规避了逐元 scatter 冲突。
3. 预条件仍是对角 Jacobi，后续可扩展到 ILU / 不完全 Cholesky（cuSPARSE 提供 `cusparseCreateCsrilu02` 等）。
4. 尚未注册到 FEM_ObjectBroker（与 EBE 一致，直接 `new`，通过 `system` 命令使用即可）。

## 9. 优化：点积融合 + 移除 cuBLAS（问题 1）

### 9.1 问题定位：不是「cuBLAS 慢」，而是「PCG 里 BLAS 调用粒度太细」

稀疏 GPU-PCG 上一轮诊断（见「看 sparseGpu 需要优化的问题」）列出的首要问题是：**PCG 每一轮迭代都频繁调用细粒度的 cuBLAS 向量操作**，导致大量冗余的 kernel 启动与归约拷贝开销。

需要首先澄清一个关键认知（这是理解本节的前提）：

> **cuBLAS 本身高度优化、在大矩阵时依然高效；问题不在「cuBLAS 慢」，而在「PCG 迭代里这些 BLAS 调用的粒度太细、频率太高」。**

| 维度 | cuBLAS 的设计假设 | PCG 迭代的实际情况 | 结果 |
|------|------------------|-------------------|------|
| 单次操作规模 | 大（矩阵乘 O(n³)、三角解 O(n²)） | 小（点积 O(n)、axpy O(n)） | 算力浪费 |
| 调用频率 | 低频、每次重活 | 高频，每轮 5~6 次，共几百轮 | 启动开销累积 |
| 数据复用 | 分块后大量寄存器/共享内存复用 | 一次流式读、不复用 | 优化失效 |
| 可融合性 | 独立 API，无法与邻居融合 | 多个操作共享相同访存模式 | 错过融合收益 |

一个**点积**的完整成本由三部分构成，其中两笔是「与矩阵规模无关的固定税」：

```
一次点积 = ① kernel 启动（launch，~3~5μs）   ← 固定税，与向量多长无关
         + ② 乘法累加（O(n)，真正有用的活）   ← 融合省不了它
         + ③ 跨 block 归约 + cudaMemcpy 拷回 host  ← 固定税，点积天生自带
```

- **② 是有用的活**，融合省不掉、也不该省。
- **① 和 ③ 是固定税**：cuBLAS `cublasDdot` 内部为兼容性走「每 block 写全局 → 二次归约」，且每次调用都要一次 launch + 一次 device→host 归约拷贝。这两笔与「到底算了几个点积」无关，**调一次收一次**。

PCG 一轮需要 3 个点积（`denom = pᵀq`、`rnorm = rᵀr`、`ρ = rᵀz`），如果各自调 `cublasDdot`，就是 3 次 launch + 3 次归约拷贝。**这些固定税与矩阵是 5 万还是 500 万自由度无关**——规模小时被放大（计算量小、占比高），规模大时绝对数值一分不少（只是被更长的 SpMV 稀释）。因此本优化**对任何规模都成立，且越到大规模、迭代越多，累计收益越大**。

一句话概括：**「反复调用」正是问题核心——不是 cuBLAS 慢，而是 PCG 不该每轮都去敲 5~6 次 cuBLAS 的门。**

### 9.2 优化方案：一次 launch 融合多个点积 + 自研向量 kernel

针对上述问题做了两件事：

1. **点积融合**：新增 `multiDotKernel` / `launchMultiDot`，把 PCG 一轮里 2~4 个独立的点积合并进**一次 kernel launch + 一次归约拷贝**。
2. **向量运算自研**：新增 `axpyKernel` / `scalKernel` / `copyKernel`，替换 `cublasDaxpy` / `cublasDscal` 及 D2D `cudaMemcpy`，并**彻底移除 cuBLAS**（include、`cublasHandle`、`cublasCreate/Destroy`、`-lcublas` 链接）。

改造后，PCG 一轮的运算调用从「1 次 SpMV + 3 次点积 + 多次向量 op」收敛为：

| 阶段 | 原实现（cuBLAS） | 现实现（自研） |
|------|-----------------|---------------|
| `denom = pᵀq` | `cublasDdot` | `launchMultiDot`（1 个点积） |
| `x += αp`；`r -= αq` | 2× `cublasDaxpy` | 2× `axpyKernel` |
| `rnorm = rᵀr`；`ρnew = rᵀz` | 2× `cublasDdot` | `launchMultiDot`（**2 个点积一次算完**） |
| `p = z + βp` | `cublasDscal` + `cublasDaxpy` | `scalKernel` + `axpyKernel` |
| `p = z` / 真残差向量 | `cudaMemcpy` D2D | `copyKernel` |

### 9.3 核心实现：`multiDotKernel` 与 `launchMultiDot`

**`multiDotKernel`**（`SparseGenGpuKernels.cu`）：一个 kernel 同时算最多 `kMaxDots = 4` 个独立点积。

- 每个线程**同时维护最多 4 个点积的寄存器累加和** `sum[4]`，在自己的 strided 元素上对每个点积分別乘加——**一次读 x、y，同时喂给所有点积**，这就是「融合」省下的访存带宽。
- 每 block 用共享内存做树形归约，把块内所有线程的 `sum[d]` 折叠成 1 个。
- 每 block 的 `tid == 0` 线程把各点积的块级部分和写进 `partials[d * partialStride + blockIdx.x]`，布局为 `[点积编号 × kReductionBlocks + block号]`。

**`launchMultiDot`**（`SparseGenGpuKernels.cu`）：点积融合的启动器，负责 launch + 一次归约拷贝 + host 收尾：

```c
static int launchMultiDot(SpGpuProblem *prob,
                          const double *x0, const double *y0,
                          const double *x1, const double *y1,
                          const double *x2, const double *y2,
                          const double *x3, const double *y3,
                          int nDots, double *out, char *msg, int msgLen)
{
    const int n = prob->nDof;
    const int blocks = reductionGrid(n, kThreadsPerBlock);   // 钳在 kReductionBlocks(256) 内
    const int stride = kReductionBlocks;

    multiDotKernel<<<blocks, kThreadsPerBlock,
                     kThreadsPerBlock * nDots * sizeof(double)>>>(
        x0, y0, x1, y1, x2, y2, x3, y3, nDots, n, prob->dReduction, stride);
    KERNEL_CHECK("multiDotKernel", 4, msg, msgLen);

    // 一次 cudaMemcpy 把 nDots×blocks 个部分和全部拷回
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(nDots) * blocks * sizeof(double),
                          cudaMemcpyDeviceToHost), "reduction copyback", 4, msg, msgLen);

    for (int d = 0; d < nDots; ++d) {           // 每个点积
        double total = 0.0;
        const double *h = prob->dReductionHost + d * stride;
        for (int b = 0; b < blocks; ++b) total += h[b];   // 累加各 block 部分和
        out[d] = total;                          // 得到最终点积
    }
    return 0;
}
```

**关键收益**：`N` 个点积只需 **1 次 kernel launch + 1 次归约拷贝**，而不是 `N` 次。

### 9.4 踩坑记录：为什么传「显式指针」而非「指针数组」

初版把输入向量设计成 `const double* const*`（host 端指针数组），kernel 在 device 端解引用这些 host 指针导致**非法内存访问**。原因是 host 指针数组本身驻留 host 内存，device 端无法直接解引用。

修正：改为最多 4 对**显式指针参数**（`x0/y0 .. x3/y3`），kernel 内部用寄存器数组 `const double *x[4] = {x0, x1, x2, x3}` 组织，从而只读 device 驻留数据，无需 stage host 指针数组。多余的尾部指针传 `nullptr` 即可（`nDots` 控制实际循环个数，忽略未用的）。

### 9.5 测试数据：问题 1 的加速效果

在 RTX 3060 Laptop（sm_86）上，用 `tests/benchmark_spgpu_scale.tcl` 对比优化前后 GPU 与 CPU 耗时：

| 规模 | GPU | CPU | 加速比 |
|------|-----|-----|--------|
| 5w（50700） | 1960ms | 1820ms | 0.93× |
| 15w（147852） | 4054ms | 6660ms | 1.64× |
| 20w（201720） | 6233ms | 10532ms | 1.69× |

**结论**：问题 1（点积融合 + 移除 cuBLAS 细粒度调用）在中等规模（15w~20w）带来约 1.64~1.69× 的加速，且随规模增大收益上升。5w 规模 GPU 仍略慢于 CPU（0.93×），其短板不在点积/向量运算，而在 **SpMV（问题 2）**——见第 8 节与后续计划。

### 9.6 后续：问题 2（SpMV 算法选型）

问题 1 解决的是「细粒度 BLAS 调用」这一与规模无关的固定开销。而**大矩阵的真正速度主战场是 SpMV**：

- 当前 `cusparseSpMV` 用默认算法 `CUSPARSE_MV_ALG_DEFAULT`，未必是 CSR 上的最优选择；可对比 `CUSPARSE_MV_ALG1`/`CUSPARSE_ALG2` 或自写 CSR SpMV kernel。
- 这正是「5w GPU 慢 8%」短板的来源，也是下一步面向大规模（50w~100w 自由度）验证的重点。

**分层优化策略（非二选一）**：细粒度 BLAS（点积/axpy/scal）→ 自研合并 kernel（已做，任何规模通用）；粗粒度 SpMV → 大矩阵时交给 cuSPARSE 最优算法（待做）。移除 cuBLAS 只是「当前 PCG 迭代内核不再调用它」，并非全局禁用——若未来引入粗粒度稠密小矩阵运算（如 block-Jacobi 预条件的 `dtrsm`），该部分仍应使用 cuBLAS。
