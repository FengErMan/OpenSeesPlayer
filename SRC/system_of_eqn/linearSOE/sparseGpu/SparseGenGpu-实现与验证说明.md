# SparseGenGpu 稀疏矩阵 GPU-PCG 求解器 —— 实现与验证说明

> 文档状态：已完成并验证。CSR 稀疏矩阵 + cuSPARSE/cuBLAS GPU-PCG，通过 `system sparsegpucg` 使用，GPU 路径与 CPU 回退路径均与 UmfPack 结果一致（误差 ~1e-13）。

## 1. 目标与定位

在 OpenSees 中新增一个**显式组装 CSR 稀疏矩阵 + GPU 并行 PCG** 求解器，与已有的 EBE-PCG（免组装、逐元）形成对照：

| 维度 | EBE-PCG（已有） | SparseGenGpu（本次新增） |
|---|---|---|
| 矩阵存储 | 逐单元局部稠密块（免组装） | 显式组装 CSR（`val/rowPtr/colInd`） |
| SpMV | 自研 kernel（`ebeSpmvKernel`） | **cuSPARSE 库**（`cusparseSpMV`） |
| 向量运算 | 自研 kernel | **cuBLAS 库**（`cublasDdot/Daxpy/Dscal`） |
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
│  cuSPARSE SpMV + cuBLAS 向量运算 + Jacobi 预条件  │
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
- `sparseGpu/cuda/SparseGenGpuKernels.cu` — CUDA 内核（cuSPARSE + cuBLAS）
- `sparseGpu/CMakeLists.txt` — 编译目标
- `tests/sparsegpucg_static.tcl` — 测试算例（对比 UmfPack）

## 4. 关键设计决策

### 4.1 自包含 SOE（不复用 SparseGenRowLinSOE）

按需求从 `LinearSOE` 直接派生，独立维护 CSR 组装（复用 `SparseGenRowLinSOE` 的 row-compacted 组装算法：对角元存每行第一个位置）。好处是与现有类解耦、可控；代价是重复了一段组装逻辑。

### 4.2 cuSPARSE 通用 API（`cusparseSpMV`）

使用 CUDA 11.x 的通用 API（`cusparseSpMatDescr_t` + `cusparseDnVecDescr_t`），而非旧版 `cusparseDcsrmv`。SpMV 输入/输出用两个 `cusparseDnVecDescr_t`（`dnP` 绑 `dP`，`dnQ` 绑 `dQ`），CSR 描述符 `matA` 在 create 时构建一次，SpMV 工作区 `dSpmvBuffer` 也一次性分配缓存。

### 4.3 cuBLAS 标量与归约

`cublasDdot`/`cublasDaxpy`/`cublasDscal` 的标量参数（`alpha`/`beta`）是 host 栈变量指针（cuBLAS 默认 `CUBLAS_POINTER_MODE_HOST`）。点积结果写到单个 device double（`dReduction`），再 `cudaMemcpy` 回 pinned host 缓冲。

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

CUDA DLL 的编译在根 `CMakeLists.txt` 的 CUDA 段（`OPS_ENABLE_CUDA_EBE` 块内）新增了一段 `add_custom_command`，将 `SparseGenGpuKernels.cu` 用 nvcc 编成 `sparseGpuCuda.dll`，额外 `-lcusparse -lcublas` 链接库（库目录从 nvcc 路径推导的 `../lib/x64` 加入 `LIB` 环境）。

```cmake
add_custom_command(
  OUTPUT "${_spgpu_dll}"
  COMMAND ${CMAKE_COMMAND} -E env "INCLUDE=..." "LIB=...;${_spgpu_cuda_root}/lib/x64"
          nvcc -ccbin ... -shared -arch=sm_86 -cudart static -Xcompiler "/MT"
          -lcusparse -lcublas -o sparseGpuCuda.dll SparseGenGpuKernels.cu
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
