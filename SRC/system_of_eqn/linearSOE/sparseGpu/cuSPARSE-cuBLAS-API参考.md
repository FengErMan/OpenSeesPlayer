# cuSPARSE / cuBLAS API 参考（EBE-PCG 与稀疏矩阵 PCG 的 CUDA 后端）

> 本文梳理 OpenSees 中两个 CUDA 求解后端实际用到的 **cuSPARSE** 与 **cuBLAS** 全部 API 函数，说明每个函数的用途、参数含义与用法。
>
> 说明：**EBE-PCG 后端**（`ebe/cuda/EBECudaKernels.cu`）全部使用自研 CUDA kernel，**没有**调用 cuSPARSE/cuBLAS；本文所列 API 均来自**稀疏矩阵 PCG 后端**（`sparseGpu/cuda/SparseGenGpuKernels.cu`）。
>
> 环境：CUDA 11.8，头文件 `<cusparse.h>` / `<cublas_v2.h>`，链接库 `cusparse.lib` / `cublas.lib`。

---

## 目录

1. [生命周期管理](#1-生命周期管理)
2. [描述符创建](#2-描述符创建)
3. [稀疏矩阵-向量乘（SpMV）](#3-稀疏矩阵-向量乘spmv)
4. [向量运算（cuBLAS Level-1）](#4-向量运算cublas-level-1)
5. [资源销毁](#5-资源销毁)
6. [一句话速查表](#6-一句话速查表)

---

## 1. 生命周期管理

### 1.1 `cusparseCreate` — 创建 cuSPARSE 句柄

```cpp
cusparseStatus_t cusparseCreate(cusparseHandle_t *handle);
```

- **用途**：创建 cuSPARSE 库的主句柄，后续所有 cuSPARSE 调用都以此为第一个参数。
- **参数**：`handle` —— 输出，句柄地址。
- **用法**：求解开始（`create` 阶段）调用一次，全程复用；配对的销毁见 `cusparseDestroy`。

```cpp
cusparseHandle_t spHandle;
cusparseStatus_t sp = cusparseCreate(&spHandle);
```

### 1.2 `cublasCreate` — 创建 cuBLAS 句柄

```cpp
cublasStatus_t cublasCreate(cublasHandle_t *handle);
```

- **用途**：创建 cuBLAS 库主句柄，后续所有 `cublasDxxx` 向量运算以此为第一个参数。
- **参数**：`handle` —— 输出，句柄地址。
- **用法**：与 `cusparseCreate` 并列，各建一个句柄；配对的销毁见 `cublasDestroy`。

```cpp
cublasHandle_t blasHandle;
cublasStatus_t bl = cublasCreate(&blasHandle);
```

---

## 2. 描述符创建

### 2.1 `cusparseCreateDnVec` — 创建稠密向量描述符

```cpp
cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t *descr,
                                     int64_t size,
                                     void *values,
                                     cudaDataType valueType);
```

- **用途**：把一块已分配好的设备向量（裸指针）包装成 cuSPARSE SpMV 能识别的**向量描述符**。
- **参数**：
  - `descr` —— 输出，描述符句柄地址；
  - `size` —— 向量长度（元素个数）；
  - `values` —— 向量数据所在的设备内存地址；
  - `valueType` —— 元素类型，本项目用 `CUDA_R_64F`（double）。
- **用法**：SpMV 的输入向量 `p` 和输出向量 `q` 各建一个，数据指针固定绑定常驻缓冲，迭代期间不换。

```cpp
cusparseDnVecDescr_t dnP, dnQ;
cusparseCreateDnVec(&dnP, nDof, dP, CUDA_R_64F);   // 输入 p
cusparseCreateDnVec(&dnQ, nDof, dQ, CUDA_R_64F);   // 输出 q
```

> 注意：SpMV 接口要求的是 `cusparseDnVecDescr_t`（向量描述符），**不是** `cusparseDnMatDescr_t`（稠密矩阵描述符）。

### 2.2 `cusparseDnVecSetValues` — 更新稠密向量描述符的数据指针

```cpp
cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t descr, void *values);
```

- **用途**：设置（更新）描述符里的 `values` 字段，即告诉描述符"这个稠密向量的数据现在位于哪块设备内存"。
- **参数**：
  - `descr` —— 输入，已创建的向量描述符；
  - `values` —— 设备内存地址（`size` 个元素，须按 `valueType` 对齐）。
- **何时需要**：**只有当描述符创建后要更换 `values` 指向的设备内存地址**时才用。典型场景：
  1. `cudaFree` 旧缓冲后重新 `cudaMalloc` 了新地址；
  2. 用同一个描述符轮流代表不同向量（每次切换前 `SetValues` 改指向）。
- **何时不需要**：若向量使用**固定地址的常驻缓冲区**（本项目 `dP`/`dQ` 正是如此），那么**就地修改数据内容**（`cublasDaxpy`/`cublasDscal`/`cudaMemcpy` 覆盖）**不需要**调用本函数——因为地址没变，描述符仍指向同一块内存。

```cpp
// 场景示例：换绑到一块新分配的缓冲
cudaMalloc(&dNew, nDof * sizeof(double));
cusparseDnVecSetValues(dnP, dNew);   // dnP 现在指向 dNew
```

> 本项目结论：`dnP`/`dnQ` 在 `create` 时绑定常驻缓冲 `dP`/`dQ`，全程地址不变，因此**没有调用** `cusparseDnVecSetValues`；即使 `spgpu_cuda_true_residual` 里 `cudaMemcpy(dP, dX, ...)` 就地覆盖了 `dP` 的内容，地址仍未变，同样无需调用。

### 2.3 `cusparseDnVecGetValues` — 读取稠密向量描述符的数据指针

```cpp
cusparseStatus_t cusparseDnVecGetValues(cusparseDnVecDescr_t descr, void **values);
```

- **用途**：从描述符读回当前绑定的 `values` 设备指针（与 `SetValues` 相反）。
- **参数**：`descr` 输入；`values` 输出，存放当前绑定的设备地址。
- **用法**：本项目未使用，仅作为配套 API 记录。

### 2.4 `cusparseCreateCsr` — 创建 CSR 稀疏矩阵描述符

```cpp
cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t *spMatDescr,
                                   int64_t rows, int64_t cols, int64_t nnz,
                                   void *csrRowOffsets, void *csrColInd, void *csrValues,
                                   cusparseIndexType_t csrRowOffsetsType,
                                   cusparseIndexType_t csrColIndType,
                                   cusparseIndexBase_t idxBase,
                                   cudaDataType valueType);
```

- **用途**：把 CSR 三件套（行偏移、列索引、数值）包装成稀疏矩阵描述符，供 `cusparseSpMV` 使用。
- **参数**：
  - `spMatDescr` —— 输出，描述符句柄地址；
  - `rows` / `cols` —— 矩阵行数 / 列数（方阵时均为 `nDof`）；
  - `nnz` —— 非零元个数；
  - `csrRowOffsets` —— 行偏移数组（设备指针，长度 `rows+1`）；
  - `csrColInd` —— 列索引数组（设备指针，长度 `nnz`）；
  - `csrValues` —— 数值数组（设备指针，长度 `nnz`）；
  - `csrRowOffsetsType` / `csrColIndType` —— 索引类型，本项目用 `CUSPARSE_INDEX_32I`（32 位 `int`）；
  - `idxBase` —— 索引起始，`CUSPARSE_INDEX_BASE_ZERO`（0-based）；
  - `valueType` —— 数值类型，`CUDA_R_64F`（double）。
- **用法**：`create` 阶段建一次，矩阵结构不变时全程复用。

```cpp
cusparseSpMatDescr_t matA;
cusparseCreateCsr(&matA, nDof, nDof, nnz,
                  dRowPtr, dColInd, dVal,
                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
```

---

## 3. 稀疏矩阵-向量乘（SpMV）

### 3.1 `cusparseSpMV_bufferSize` — 查询 SpMV 工作区大小

```cpp
cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t handle,
                                         cusparseOperation_t opA,
                                         const void *alpha,
                                         cusparseSpMatDescr_t matA,
                                         cusparseDnVecDescr_t vecX,
                                         const void *beta,
                                         cusparseDnVecDescr_t vecY,
                                         cudaDataType computeType,
                                         cusparseSpMVAlg_t alg,
                                         size_t *bufferSize);
```

- **用途**：计算执行 `y = α·op(A)·x + β·y` 所需的临时工作区（scratch buffer）字节数，**不做实际计算**。
- **参数**：
  - `handle` —— cuSPARSE 句柄；
  - `opA` —— 是否转置，`CUSPARSE_OPERATION_NON_TRANSPOSE`（算 `A·x`）或 `CUSPARSE_OPERATION_TRANSPOSE`（算 `Aᵀ·x`）；
  - `alpha` —— 标量 α（`A·x` 的系数）；
  - `matA` —— 稀疏矩阵描述符（`cusparseCreateCsr` 所得）；
  - `vecX` —— 输入向量描述符；
  - `beta` —— 标量 β（`y` 旧值的系数）；
  - `vecY` —— 输出向量描述符；
  - `computeType` —— 计算精度，`CUDA_R_64F`；
  - `alg` —— 算法选择，`CUSPARSE_SPMV_ALG_DEFAULT`（自动选最优）；
  - `bufferSize` —— **输出**，所需字节数。
- **用法**：在真正调用 `cusparseSpMV` **之前**调用一次，据此分配工作区；矩阵结构不变时大小不变，可只查一次。

### 3.2 `cusparseSpMV` — 执行稀疏矩阵-向量乘

```cpp
cusparseStatus_t cusparseSpMV(cusparseHandle_t handle,
                              cusparseOperation_t opA,
                              const void *alpha,
                              cusparseSpMatDescr_t matA,
                              cusparseDnVecDescr_t vecX,
                              const void *beta,
                              cusparseDnVecDescr_t vecY,
                              cudaDataType computeType,
                              cusparseSpMVAlg_t alg,
                              void *externalBuffer);
```

- **用途**：真正执行 `y = α·op(A)·x + β·y`。
- **参数**：与 `cusparseSpMV_bufferSize` 完全对应，最后多一个：
  - `externalBuffer` —— 工作区指针（按 `bufferSize` 用 `cudaMalloc` 分配好的显存）。
- **用法**：本项目封装为 `spmv` 函数，`α=1.0, β=0.0`，即纯 `q = A·p`。

```cpp
const double alpha = 1.0, beta = 0.0;
cusparseSpMV(spHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
             &alpha, matA, dnP, &beta, dnQ,
             CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dSpmvBuffer);
```

---

## 4. 向量运算（cuBLAS Level-1）

> 以下函数第一个参数都是 `cublasHandle_t` 句柄；`incx`/`incy` 是步长（本项目均为 1，即连续元素）；标量 `α`/`β` 在 CUDA 11.8 下可用**主机指针**（`&alpha` 形式），cuBLAS 会内部处理。

### 4.1 `cublasDdot` — 向量点积

```cpp
cublasStatus_t cublasDdot(cublasHandle_t handle, int n,
                          const double *x, int incx,
                          const double *y, int incy,
                          double *result);
```

- **用途**：计算 `result = xᵀy`（两个 n 维向量的点积）。
- **参数**：`n` 元素个数；`x`/`y` 两个设备向量；`incx`/`incy` 步长；`result` **主机端单元素缓冲区**（存放结果）。
- **指针模式（关键）**：cuBLAS 句柄默认是 `CUBLAS_POINTER_MODE_HOST`，`cublasDdot` 的 `result` **必须指向主机内存**。若传设备指针则属未定义行为。本项目用 **pinned 主机缓冲** `dReductionHost`（`cudaMallocHost` 分配）直接接收结果，无需再 `cudaMemcpy` 回传。
- **用法**：本项目用于三处——`denom = p·q`、`rho = r·z`、以及 `‖r‖² = r·r`（配合 `sqrt` 代替 `cublasDnrm2`）。

```cpp
double *dReductionHost;   // 主机端 pinned 缓冲，sizeof(double)
cublasDdot(blasHandle, n, dP, 1, dQ, 1, dReductionHost);
```

### 4.2 `cublasDaxpy` — 向量加乘

```cpp
cublasStatus_t cublasDaxpy(cublasHandle_t handle, int n,
                           const double *alpha,
                           const double *x, int incx,
                           double *y, int incy);
```

- **用途**：计算 `y = α·x + y`（就地更新 `y`）。
- **参数**：`n` 元素个数；`alpha` 标量（主机指针）；`x` 源向量；`y` 目标向量（同时读写）；`incx`/`incy` 步长。
- **用法**：本项目用于 PCG 的向量更新——`x += α·p`、`r -= α·q`（`α` 取负）、`p = z + β·p`、真残差 `q = b - A·x`。

```cpp
double alpha = rho / denom;
cublasDaxpy(blasHandle, n, &alpha, dP, 1, dX, 1);   // x += alpha * p
```

### 4.3 `cublasDscal` — 向量缩放

```cpp
cublasStatus_t cublasDscal(cublasHandle_t handle, int n,
                           const double *alpha,
                           double *x, int incx);
```

- **用途**：计算 `x = α·x`（向量整体缩放）。
- **参数**：`n` 元素个数；`alpha` 标量（主机指针）；`x` 目标向量（就地）；`incx` 步长。
- **用法**：本项目用于 `p = β·p`（搜索方向缩放）与真残差里 `q = -q`。

```cpp
double beta = rhoNew / rho;
cublasDscal(blasHandle, n, &beta, dP, 1);   // p = beta * p
```

---

## 5. 资源销毁

### 5.1 `cusparseDestroyDnVec` — 销毁稠密向量描述符

```cpp
cusparseStatus_t cusparseDestroyDnVec(cusparseDnVecDescr_t descr);
```

- **用途**：释放 `cusparseCreateDnVec` 创建的向量描述符。
- **参数**：`descr` 描述符句柄。

### 5.2 `cusparseDestroySpMat` — 销毁稀疏矩阵描述符

```cpp
cusparseStatus_t cusparseDestroySpMat(cusparseSpMatDescr_t spMatDescr);
```

- **用途**：释放 `cusparseCreateCsr` 创建的矩阵描述符。
- **参数**：`spMatDescr` 描述符句柄。

### 5.3 `cublasDestroy` — 销毁 cuBLAS 句柄

```cpp
cublasStatus_t cublasDestroy(cublasHandle_t handle);
```

- **用途**：释放 `cublasCreate` 创建的句柄。
- **参数**：`handle` 句柄。

### 5.4 `cusparseDestroy` — 销毁 cuSPARSE 句柄

```cpp
cusparseStatus_t cusparseDestroy(cusparseHandle_t handle);
```

- **用途**：释放 `cusparseCreate` 创建的句柄。
- **参数**：`handle` 句柄。

> 销毁顺序：先销毁描述符（`dnP`/`dnQ`/`matA`），再销毁句柄（`blasHandle`/`spHandle`）。

---

## 6. 一句话速查表

| API | 分类 | 一句话用途 |
|---|---|---|
| `cusparseCreate` | 句柄 | 创建 cuSPARSE 主句柄 |
| `cublasCreate` | 句柄 | 创建 cuBLAS 主句柄 |
| `cusparseCreateDnVec` | 描述符 | 把设备向量包成 SpMV 的向量描述符 |
| `cusparseDnVecSetValues` | 描述符 | 更新描述符绑定的设备数据指针（换地址才用） |
| `cusparseDnVecGetValues` | 描述符 | 读回描述符当前绑定的设备数据指针 |
| `cusparseCreateCsr` | 描述符 | 把 CSR 三件套包成稀疏矩阵描述符 |
| `cusparseSpMV_bufferSize` | SpMV | 查询 `y=αAx+βy` 所需工作区字节数 |
| `cusparseSpMV` | SpMV | 真正执行 `y=αAx+βy` |
| `cublasDdot` | 向量 | 点积 `xᵀy` |
| `cublasDaxpy` | 向量 | `y=αx+y` |
| `cublasDscal` | 向量 | `x=αx` |
| `cusparseDestroyDnVec` | 销毁 | 释放向量描述符 |
| `cusparseDestroySpMat` | 销毁 | 释放矩阵描述符 |
| `cublasDestroy` | 销毁 | 释放 cuBLAS 句柄 |
| `cusparseDestroy` | 销毁 | 释放 cuSPARSE 句柄 |

---

## 附：SpMV 完整调用链

```cpp
// 1) 创建句柄
cusparseCreate(&spHandle);
cublasCreate(&blasHandle);

// 2) 创建描述符（矩阵 + 输入/输出向量）
cusparseCreateCsr(&matA, n, n, nnz, dRowPtr, dColInd, dVal,
                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
cusparseCreateDnVec(&dnP, n, dP, CUDA_R_64F);
cusparseCreateDnVec(&dnQ, n, dQ, CUDA_R_64F);

// 3) 查询并分配工作区
size_t bufSize;
cusparseSpMV_bufferSize(spHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, matA, dnP, &beta, dnQ,
                        CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bufSize);
cudaMalloc(&dSpmvBuffer, bufSize);

// 4) 执行 q = A p
cusparseSpMV(spHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
             &alpha, matA, dnP, &beta, dnQ,
             CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, dSpmvBuffer);
```
