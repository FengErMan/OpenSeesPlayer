# EBE-PCG GPU 加速：代码与接口详解

> 本文档面向**希望快速理解 EBE-PCG 的 GPU 化实现逻辑与代码执行流程**的读者（包括后续接手的智能体）。
> 目标：讲清楚「某个类/变量是干什么的」「某个函数是怎么执行的」「.cu 的 CUDA 函数是如何被封装成 C 接口、再被 .cpp 调用的」。
>
> 配套文件位置：
> - CUDA 内核：`SRC/system_of_eqn/linearSOE/ebe/cuda/EBECudaKernels.cu`
> - 运行时桥接（MinGW 侧）：`SRC/system_of_eqn/linearSOE/ebe/EBECudaAccelerator.{h,cpp}`
> - 方程组（数据源 + 展平）：`SRC/system_of_eqn/linearSOE/ebe/EBELinSOE.{h,cpp}`
> - 求解器（PCG 主循环）：`SRC/system_of_eqn/linearSOE/ebe/EBEPCGSolver.{h,cpp}`
> - 构建配置：`CMakeLists.txt`（第 125~211 行）

---

## 目录

1. [一句话总览](#1-一句话总览)
2. [为什么是这个架构](#2-为什么是这个架构)
3. [三层职责划分](#3-三层职责划分)
4. [核心数据结构](#4-核心数据结构)
5. [CUDA 侧：内核与导出函数](#5-cuda-侧内核与导出函数)
6. [主机侧：运行时加载与封装](#6-主机侧运行时加载与封装)
7. [求解器：GPU PCG 主循环](#7-求解器gpu-pcg-主循环)
8. [数据流全景：一次 solve 的完整旅程](#8-数据流全景一次-solve-的完整旅程)
9. [关键实现细节与坑](#9-关键实现细节与坑)
10. [图着色优化：消除 atomicAdd](#10-图着色优化消除-atomicadd)
11. [构建与运行](#11-构建与运行)

---

## 1. 一句话总览

**整个 PCG 迭代都搬到了 GPU 上**：矩阵向量乘（`A·p`）、对角 Jacobi 预条件、以及所有向量运算（axpy / 点积 / 范数 / 拷贝 / 清零）都在显存里执行。CPU 侧只负责：

1. 在每次装配后，把「单元矩阵 + 预条件对角」**展平成连续数组**并上传一次；
2. 每次求解时上传右端项 `b`，最后下载解 `x`；
3. 每次迭代只**回传 3 个标量**（`denom`、`rnorm`、`rhoNew`）做收敛判断和 SPD 检查。

这样 PCIe 传输量从「每次迭代 2 个 n 维向量」降到了「每次迭代几个标量」。

---

## 2. 为什么是这个架构

这是理解整个设计的**第一性原理**，必须先说清楚。

**硬约束**：OpenSees 主程序用 **MinGW** 编译，而 **nvcc 无法以 MinGW 作为主机编译器**（nvcc 需要 MSVC 的 `cl.exe` 做 host pass）。

由此产生两个直接后果：

| 后果 | 解决方案 |
|---|---|
| CUDA 代码不能直接编进 MinGW 主程序 | 把 `.cu` 单独用 nvcc 编成 **`ebeCuda.dll`**，主程序运行时 `LoadLibraryA` 动态加载 |
| 两边 ABI 不同，不能共享 C++ 类 | 通过**纯 C ABI**（`extern "C"` 导出的函数 + 裸指针/数组）通信，双方各自用 `void*` 句柄传递问题对象 |

**设计原则**（贯穿全部代码）：

- **惰性加载**：DLL 在第一次 solve 时才加载，且失败只加载一次（`loadTried` 标志）。
- **静默回退**：任何失败（无 DLL、无 GPU、上传失败、内核失败）都回退到 CPU 路径，保证任何机器都能跑。
- **数据驻留**：问题数据（矩阵、向量）上传一次后常驻显存，迭代期间不重复传输。

---

## 3. 三层职责划分

代码分三层，每层职责单一：

```
┌─────────────────────────────────────────────────────┐
│  EBEPCGSolver.cpp（求解器层）                         │
│  · PCG 主循环、收敛判断、SPD 检查、回退逻辑           │
│  · 决定"走 GPU 还是走 CPU"                           │
└───────────────────────┬─────────────────────────────┘
                        │ 调用方法（C++ 接口）
┌───────────────────────▼─────────────────────────────┐
│  EBECudaAccelerator.{h,cpp}（桥接层，MinGW 侧）        │
│  · LoadLibrary 加载 ebeCuda.dll                      │
│  · GetProcAddress 取函数指针                          │
│  · 把 C++ 调用翻译成 C ABI 调用                        │
└───────────────────────┬─────────────────────────────┘
                        │ 调用 C 导出函数（纯 C ABI）
┌───────────────────────▼─────────────────────────────┐
│  EBECudaKernels.cu（CUDA 层，nvcc 侧）                │
│  · __global__ 内核：SpMV、axpy、dot、norm、预条件      │
│  · extern "C" 导出函数：create/destroy/begin/init/    │
│    step/true_residual/get_solution/device_name        │
│  · 显存分配、内核启动、归约收尾                        │
└─────────────────────────────────────────────────────┘
```

数据源头在 `EBELinSOE.cpp`：它保存每个单元的局部矩阵（`Contribution`），并在需要时**展平成连续数组**供桥接层上传。

---

## 4. 核心数据结构

### 4.1 `Contribution`（EBELinSOE.h 中的内嵌结构体）

EBE 求解器的基本单位：**一个单元（或一个 DOF_Group）对全局系统的贡献**。

```cpp
struct Contribution {
    Matrix matrix;              // 深拷贝的局部矩阵（m_active × m_active）
    ID id;                      // 深拷贝的方程号（长度 = 原局部自由度 n）
    double fact;                // 缩放因子（如 cFactor、fact）

    std::vector<int> activeGlobal;  // 活跃自由度对应的全局方程号（>=0）
    std::vector<int> activeLocal;   // 活跃自由度对应的局部行/列号
    std::vector<double> diag;       // 各活跃自由度的对角预条件值（a_ii * fact）
};
```

**关键概念：活跃自由度（active DOF）映射。**

`id` 里存的是每个局部自由度对应的全局方程号。约束自由度（被 `fix` 固定的）方程号为 **负数**（OpenSees 约定），不参与求解。因此：

- `activeGlobal[k] = id(activeLocal[k])`，且 `activeGlobal[k] >= 0`。
- 只有活跃自由度才进入矩阵向量乘和预条件，内层循环**无需做负号判断**。

**为什么要深拷贝 `matrix` 和 `id`？** 这是之前踩过的关键 bug：OpenSees 的 `FE_Element::theMatrices[]` 是**静态共享矩阵池**，相同自由度的单元共享同一个切线矩阵对象，`formTangent` 会逐个覆盖它。若只存指针，所有单元会别名到最后一个单元的矩阵。所以必须 `c.matrix = matrix;` 深拷贝。

### 4.2 `EbeProblem`（EBECudaKernels.cu 中的结构体）

**显存侧的"问题句柄"**，上传后常驻显存。这是 C 层和 CUDA 层之间的核心对象，通过 `void*` 指针传递。

```cpp
struct EbeProblem {
    int nDof;        // 全局方程数
    int nContrib;    // 贡献（单元）数
    int threads;     // 每 block 线程数（= 256）

    // ---- 单元矩阵数据（上传一次，装配变更才重传）----
    int    *dSlotOff;   // 长度 nContrib+1：每个贡献在 gidx 中的起始偏移
    int    *dBlkOff;    // 长度 nContrib+1：每个贡献在 blk 中的起始偏移
    int    *dMsz;       // 长度 nContrib：每个贡献的活跃自由度 m
    int    *dGidx;      // 长度 totalSlots：所有贡献的全局方程号（拼接）
    double *dBlk;       // 长度 totalBlk：所有贡献的稠密 m×m 块（行主序拼接）
    double *dFact;      // 长度 nContrib：缩放因子

    // ---- 图着色（用于无原子 SpMV，见第 10 节）----
    int nColors;             // 颜色数（>=1，<= nContrib）
    int    *dColorOf;        // 长度 nContrib：每个贡献的颜色（0-based）
    int    *dColorStart;     // 长度 nColors+1：每个颜色在 dColorIds 中的起始偏移
    int    *dColorIds;       // 长度 nContrib：按颜色重排后的贡献索引
    std::vector<int> hColorStart;   // dColorStart 的主机副本（launch 循环用）

    // ---- 预条件器 ----
    double *dDiag;      // 长度 nDof：装配后的逆对角 1/A_ii

    // ---- 常驻 PCG 向量（各长度 nDof）----
    double *dX;   // 解增量
    double *dR;   // 残差
    double *dZ;   // 预条件残差 z = M⁻¹r
    double *dP;   // 搜索方向
    double *dQ;   // A·p
    double *dB;   // 右端项

    // ---- 归约临时区 ----
    double *dReduction;      // 设备端：每 block 的部分和
    double *dReductionHost;  // pinned 主机端：收尾归约用
};
```

> 注意 `d` 前缀代表 device（显存）。所有 `dXxx` 都是 `cudaMalloc` 分配的显存指针。

### 4.3 `EBECudaAccelerator`（EBECudaAccelerator.h 中的类）

**MinGW 侧的桥接类**，是求解器与 DLL 之间的唯一入口。它不包含任何 CUDA 代码，只负责动态加载和函数指针管理。

```cpp
class EBECudaAccelerator {
public:
    bool upload(...);        // 上传展平后的问题 + 预条件对角
    bool beginSolve(...);    // 上传 b、清零 x
    bool pcgInit(...);       // 初始化迭代
    bool pcgStep(...);       // 一步 PCG
    bool trueResidual(...);  // 真残差范数
    bool getSolution(...);   // 下载解
    void release();          // 释放显存问题
    bool isAvailable() const;

private:
    bool ensureLoaded();     // 惰性加载 DLL
    void *lib;               // LoadLibrary 句柄
    void *problem;           // 显存问题句柄（对应 EbeProblem*）
    int nDof, nContrib;
    bool available;          // DLL + 设备可用
    bool loadTried;          // 是否已尝试加载（失败不重试）
    bool uploaded;

    // 8 个函数指针，存成裸地址避免头文件依赖 windows.h
    void *fnCreate, *fnBeginSolve, *fnPcgInit, *fnPcgStep,
         *fnTrueResidual, *fnGetSolution, *fnDestroy, *fnDeviceName;
};
```

### 4.4 三个状态标志（贯穿全流程，必须理解）

| 标志 | 位置 | 含义 |
|---|---|---|
| `cudaDirty` | `EBELinSOE` | 贡献列表已变更（装配/`addA`/`zeroA` 后），显存副本过期，需重新展平+上传 |
| `cudaUnusable` | `EBELinSOE` | **粘性失败**标志：GPU 路径一旦失败，本次分析永久回退 CPU（不再重试） |
| `available` | `EBECudaAccelerator` | DLL 已加载且设备可用（`ensureLoaded` 成功） |

它们的协作逻辑：

- `addA` / `zeroA` / `setSize` → 设 `cudaDirty = true`（数据变了）。
- `ensureCudaUploaded()` → 若 `cudaDirty`，重新展平并 `upload()`；`upload` 失败则 `cudaUnusable = true`。
- `solveOnGPU()` → 若 `cudaUnusable`，直接返回 -1（走 CPU）。

---

## 5. CUDA 侧：内核与导出函数

文件 `EBECudaKernels.cu`。分两部分：**内核**（`__global__`，在 GPU 上跑）和**导出函数**（`extern "C"`，供 CPU 调用）。

### 5.1 内核（GPU 上执行的函数）

| 内核 | 作用 | 并行策略 |
|---|---|---|
| `ebeSpmvKernel` | EBE 矩阵向量乘 `Ap = A·p`（原子累加版，**已被 `ebeSpmvColorKernel` 取代**） | 一个贡献一个 block，一行一个线程 |
| `ebeSpmvColorKernel` | EBE 矩阵向量乘 `Ap = A·p`（**图着色版，无原子操作**） | 按颜色分组，一色一次 launch |
| `vecZeroKernel` | 向量清零 | 一维线性映射 |
| `vecCopyKernel` | 向量拷贝 | 一维线性映射 |
| `vecAxpyKernel` | `y = a·x + b·y` | 一维线性映射 |
| `vecDotKernel` | 点积（block 并行归约） | block 归约 + 共享内存 |
| `vecNorm2Kernel` | 平方和（求 2-范数用） | block 归约 + 共享内存 |
| `vecPrecondKernel` | 对角预条件 `z = r/diag` | 一维线性映射 |

#### 重点：`ebeSpmvKernel`（整个求解器最热的内核）

```cpp
__global__ void ebeSpmvKernel(const double *blk, const int *gidx,
                              const int *slotOff, const int *blkOff,
                              const int *msz, const double *fact,
                              const double *p, double *ap, int nContrib)
{
    for (int c = blockIdx.x; c < nContrib; c += gridDim.x) {
        const int m = msz[c];                    // 该贡献的活跃自由度
        const double *A = blk + blkOff[c];       // 该贡献的 m×m 块
        const int *g = gidx + slotOff[c];        // 该贡献的全局方程号
        const double fc = fact[c];               // 缩放因子

        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            const double *row = A + (long long)i * m;   // 第 i 行
            double sum = 0.0;
            for (int j = 0; j < m; ++j)
                sum += row[j] * p[g[j]];         // 行内点积（局部）
            if (sum != 0.0)
                atomicAdd(&ap[g[i]], fc * sum);  // scatter 累加回全局
        }
    }
}
```

**执行逻辑**：
1. 每个线程 block 处理一个贡献 `c`（多个 block 时用 `gridDim.x` 跨步循环覆盖所有贡献）。
2. block 内，每个线程处理一行 `i`（用 `threadIdx.x` 跨步覆盖所有 `m` 行）。
3. 行内用 `g[j]` 从全局向量 `p` 中 gather，算出行点积 `sum`。
4. 用 `atomicAdd` 把 `fc*sum` scatter 加回 `ap[g[i]]`。

**为什么用 `atomicAdd`？** 相邻单元共享全局自由度（节点），多个贡献会对同一个 `ap[g]` 累加。若不用原子操作会写冲突（数据竞争）。

**性能瓶颈与改进**：`atomicAdd` 散点累加是 GPU 上最慢的写模式（3D brick 里每个节点被 8 个单元共享，原子写冲突严重）。**现已用图着色消除**——`ebeSpmvColorKernel` 按颜色分组，同色单元无共享 DOF，可安全用普通写。详见[第 10 节](#10-图着色优化消除-atomicadd)。

#### 重点：归约模式（`vecDotKernel` / `vecNorm2Kernel`）

点积和范数需要把 n 个元素归约成 1 个标量，这是 PCG 里唯一的"跨线程通信"操作：

```cpp
__global__ void vecDotKernel(const double *x, const double *y,
                             double *partial, int n)
{
    extern __shared__ double smem[];       // 共享内存
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    double sum = 0.0;
    for (; i < n; i += gridDim.x * blockDim.x)   // 跨步累加
        sum += x[i] * y[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {  // 树形归约
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = smem[0];   // 每 block 出一个部分和
}
```

**两级归约**：
1. **block 内**：每个线程先跨步累加自己的部分，再用共享内存做**树形归约**（`s` 每次折半），得到该 block 的部分和。
2. **block 间**：每 block 把部分和写到 `partial[blockIdx.x]`，CPU 侧 `finishReduction` 再把 `blocks` 个部分和加起来。

`kReductionBlocks = 256` 限制了最多 256 个 block 参与归约，避免部分和数组过大。

### 5.2 导出函数（`extern "C"`，CPU 调用的入口）

这是 **`.cu` 函数被 `.cpp` 使用的关键**：`extern "C"` 保证函数名不被 C++ name mangling 破坏，`__declspec(dllexport)` 保证符号被导出到 DLL。

| 导出函数 | 签名要点 | 作用 |
|---|---|---|
| `ebe_cuda_create` | `int(void**, int nDof, int nContrib, ..., const int* colorOf, int nColors, char* msg, int msgLen)` | 分配显存、上传问题数据 + 图着色，返回 `EbeProblem*` 句柄 |
| `ebe_cuda_destroy` | `void(void*)` | 释放显存 |
| `ebe_cuda_device_name` | `int(char* buf, int bufLen)` | 返回设备名（诊断用） |
| `ebe_cuda_begin_solve` | `int(void*, const double* b, int nDof, ...)` | 上传 b、清零 x |
| `ebe_cuda_pcg_init` | `int(void*, double* rhoOut, ...)` | 初始化迭代，返回初始 ρ |
| `ebe_cuda_pcg_step` | `int(void*, double rho, double* denom, double* rnorm, double* rhoNew, ...)` | 一步 PCG，返回 3 个标量 |
| `ebe_cuda_true_residual` | `int(void*, double* normOut, ...)` | 计算真残差范数 |
| `ebe_cuda_get_solution` | `int(void*, double* x, int nDof, ...)` | 下载解 x |

**统一的错误处理约定**：所有函数返回 `int`（0 = 成功，非 0 = 失败），失败原因写入 `msg`（`char*` + `msgLen`）。这是 C ABI 下传递错误信息的标准做法（无法抛 C++ 异常）。

#### 重点：`ebe_cuda_create` 的数据上传

```cpp
__declspec(dllexport) int ebe_cuda_create(void **out, int nDof, int nContrib, ...)
{
    cudaSetDevice(0);                          // 选设备 0
    EbeProblem *prob = new EbeProblem();       // 分配主机侧句柄

    // 批量上传单元矩阵数据（用结构体数组 + 循环统一处理）
    struct { void **ptr; size_t bytes; const void *src; const char *name; } copies[] = {
        {&prob->dSlotOff, (nContrib+1)*sizeof(int), slotOff, "slotOff"},
        {&prob->dBlkOff,  (nContrib+1)*sizeof(int), blkOff,  "blkOff"},
        {&prob->dMsz,     nContrib*sizeof(int),      msz,     "msz"},
        {&prob->dGidx,    totalSlots*sizeof(int),    gidx,    "gidx"},
        {&prob->dBlk,     totalBlk*sizeof(double),   blk,     "blk"},
        {&prob->dFact,    nContrib*sizeof(double),   fact,    "fact"},
        {&prob->dDiag,    nDof*sizeof(double),       diag,    "diag"},
    };
    for (...) { cudaMalloc(ptr, bytes); cudaMemcpy(*ptr, src, bytes, HostToDevice); }

    // 分配常驻向量 + 归约区
    for (each of dX/dR/dZ/dP/dQ/dB) cudaMalloc(nDof * sizeof(double));
    cudaMalloc(dReduction, kReductionBlocks * sizeof(double));
    cudaMallocHost(dReductionHost, kReductionBlocks * sizeof(double));  // pinned

    *out = prob;   // 返回句柄
    return 0;
}
```

**为什么用 `cudaMallocHost`（pinned memory）？** pinned 内存允许 `cudaMemcpy` 走 DMA，比普通可分页内存的拷贝快，用于归约标量的高频回传（每次迭代 2~3 次）。

#### 重点：`ebe_cuda_pcg_step`（一次完整 PCG 迭代）

```cpp
__declspec(dllexport) int ebe_cuda_pcg_step(void *handle, double rho,
                                            double *denomOut, double *rnormOut,
                                            double *rhoNewOut, ...)
{
    // 1. q = A·p
    cudaMemset(dQ, 0, n*sizeof(double));
    ebeSpmvKernel<<<nContrib, threads>>>(...dP...dQ...);

    // 2. denom = p·q（归约，回传标量）
    vecDotKernel<<<blocks, t, t*sizeof(double)>>>(dP, dQ, dReduction, n);
    cudaMemcpy(dReductionHost, dReduction, blocks*sizeof(double), DeviceToHost);
    double denom = finishReduction(prob, blocks);

    double alpha = rho / denom;

    // 3. x += alpha·p ; r -= alpha·q
    vecAxpyKernel<<<>>>(alpha, dP, 1.0, dX, n);
    vecAxpyKernel<<<>>>(-alpha, dQ, 1.0, dR, n);

    // 4. rnorm = ||r||（归约，回传标量）
    vecNorm2Kernel<<<>>>(dR, dReduction, n);
    cudaMemcpy(dReductionHost, dReduction, ...);
    double rnorm = sqrt(finishReduction(prob, blocks));

    // 5. z = M⁻¹·r
    vecPrecondKernel<<<>>>(dDiag, dR, dZ, n);

    // 6. rhoNew = r·z（归约，回传标量）
    vecDotKernel<<<>>>(dR, dZ, dReduction, n);
    cudaMemcpy(dReductionHost, dReduction, ...);
    double rhoNew = finishReduction(prob, blocks);

    // 7. p = z + beta·p
    double beta = rhoNew / rho;
    vecAxpyKernel<<<>>>(1.0, dZ, beta, dP, n);

    cudaDeviceSynchronize();
    return 0;
}
```

对应标准 PCG 迭代的数学公式：

```
q     = A·p
denom = pᵀ·q          →  α = ρ / denom
x     = x + α·p
r     = r - α·q
rnorm = ‖r‖₂
z     = M⁻¹·r
rhoNew= rᵀ·z          →  β = rhoNew / ρ
p     = z + β·p
```

**注意**：`rho`（上一次的 ρ）由 CPU 传入，`denom`/`rnorm`/`rhoNew` 由内核算出后回传给 CPU。这是"向量驻留 + 标量回传"方案的核心——**向量全程在显存，只有标量过 PCIe**。

---

## 6. 主机侧：运行时加载与封装

文件 `EBECudaAccelerator.cpp`。这层把「`.cu` 导出的 C 函数」封装成「求解器能直接调用的 C++ 方法」。

### 6.1 跨平台动态加载抽象

```cpp
#ifdef _WIN32
#  include <windows.h>
typedef HMODULE LibHandle;
typedef FARPROC LibSymbol;
static LibHandle libOpen(const char *n) { return ::LoadLibraryA(n); }
static LibSymbol libSymbol(LibHandle l, const char *n) { return ::GetProcAddress(l, n); }
static void libClose(LibHandle l) { ::FreeLibrary(l); }
#else
#  include <dlfcn.h>
typedef void *LibHandle;
typedef void *LibSymbol;
static LibHandle libOpen(const char *n) { return ::dlopen(n, RTLD_NOW); }
static LibSymbol libSymbol(LibHandle l, const char *n) { return ::dlsym(l, n); }
static void libClose(LibHandle l) { ::dlclose(l); }
#endif
```

用宏隔离 Windows（`LoadLibraryA`/`GetProcAddress`）和 Linux（`dlopen`/`dlsym`），使同一套代码两端都能编译。

### 6.2 函数指针类型声明

这一段定义了 **8 个「函数指针类型」**，是连接 MinGW 主程序和 CUDA DLL 的关键一环。

```cpp
typedef int (*EbeCudaCreateFn)(void **, int, int, const int *, const int *,
                               const int *, const int *, const double *,
                               const double *, const double *, char *, int);
typedef int (*EbeCudaBeginSolveFn)(void *, const double *, int, char *, int);
typedef int (*EbeCudaPcgInitFn)(void *, double *, char *, int);
typedef int (*EbeCudaPcgStepFn)(void *, double, double *, double *, double *, char *, int);
typedef int (*EbeCudaTrueResidualFn)(void *, double *, char *, int);
typedef int (*EbeCudaGetSolutionFn)(void *, double *, int, char *, int);
typedef void (*EbeCudaDestroyFn)(void *);
typedef int (*EbeCudaDeviceNameFn)(char *, int);
```

#### 这段在干什么

**它在"描述"每个 C 导出函数长什么样（签名），而不是在定义函数。**

`.cu` 文件用 `extern "C"` 导出了 8 个函数，但 `.cpp` 编译时**看不到这些函数的声明**（它们在被单独编译的 DLL 里），所以没法直接写 `ebe_cuda_create(...)` 来调用。解决方案是：

1. 运行时用 `GetProcAddress` 拿到函数的**裸地址**；
2. 把裸地址**解释成**正确的函数指针类型；
3. 通过这个函数指针去调用。

而 `typedef int (*EbeCudaCreateFn)(...)` 就是在定义这个「函数指针类型」，告诉编译器：*"`EbeCudaCreateFn` 这种变量，指向一个「接受这些参数、返回 `int`」的函数。"*

#### 逐行拆解（拿第一行举例）

```cpp
typedef int (*EbeCudaCreateFn)(void **, int, int, const int *, ...);
```

| 部分 | 含义 |
|---|---|
| `typedef ... EbeCudaCreateFn` | 定义一个**类型**，名字叫 `EbeCudaCreateFn` |
| `int` | 函数**返回类型**是 `int` |
| `(*EbeCudaCreateFn)` | 这是一个**函数指针**（星号表示"指向函数的指针"） |
| `(void**, int, int, ...)` | 函数的**参数列表** |

所以读作：**「`EbeCudaCreateFn` 是『指向返回 int、接受这些参数的函数』的指针类型」**。

#### 8 个 typedef 与 DLL 函数的对应关系

| typedef 类型名 | 对应 DLL 里的导出函数 | 返回 | 参数（简化） |
|---|---|---|---|
| `EbeCudaCreateFn` | `ebe_cuda_create` | int | 问题句柄 + 全部数据 + msg |
| `EbeCudaBeginSolveFn` | `ebe_cuda_begin_solve` | int | 句柄 + b + nDof + msg |
| `EbeCudaPcgInitFn` | `ebe_cuda_pcg_init` | int | 句柄 + rho + msg |
| `EbeCudaPcgStepFn` | `ebe_cuda_pcg_step` | int | 句柄 + rho + 3 个标量 + msg |
| `EbeCudaTrueResidualFn` | `ebe_cuda_true_residual` | int | 句柄 + norm + msg |
| `EbeCudaGetSolutionFn` | `ebe_cuda_get_solution` | int | 句柄 + x + nDof + msg |
| `EbeCudaDestroyFn` | `ebe_cuda_destroy` | **void** | 句柄 |
| `EbeCudaDeviceNameFn` | `ebe_cuda_device_name` | int | buf + bufLen |

**关键约束**：这些 `typedef` 的**参数列表和返回类型，必须与 `.cu` 里 `extern "C"` 导出的函数签名完全一致**——否则运行时调用就是未定义行为（参数错位、崩溃）。它们是 `.cu` 和 `.cpp` 之间的"接口契约"：`.cu` 负责实现契约，`.cpp` 负责遵守契约。

#### 完整的调用链（三段式）

```cpp
// ① 声明函数指针类型（就是本节的 8 个 typedef）
typedef int (*EbeCudaCreateFn)(void **, int, int, ...);

// ② 运行时从 DLL 拿到函数地址（先存成裸 void*）
void *fnCreate;   // 类成员变量
fnCreate = ... GetProcAddress(dll, "ebe_cuda_create") ...;

// ③ 调用时，把 void* 强转成声明的函数指针类型，再调用
EbeCudaCreateFn create = reinterpret_cast<EbeCudaCreateFn>(
                              reinterpret_cast<uintptr_t>(fnCreate));
int rc = create(&devProblem, nDof, nContrib, ...);   // 真正调用 DLL 里的函数
```

第 ③ 步的 `reinterpret_cast<EbeCudaCreateFn>` 正是用了第 ① 步定义的类型——把裸地址"翻译"成一个可调用的函数指针。

#### 一个类比

把 DLL 里的 8 个函数想象成 8 个**接口各异的插座**：

- 这 8 个 `typedef` = 给每个插座**画的接线图**（几根脚、什么脚、怎么接）；
- `GetProcAddress` = **找到插座位置**（拿到地址）；
- `reinterpret_cast<EbeCudaCreateFn>` = **照着接线图插线**（把地址解释成正确函数指针）；
- `create(...)` = **通电使用**（真正调用）。

接线图（typedef）画错了，插上去就短路（崩溃）。

### 6.3 `ensureLoaded()`：惰性加载 + 符号解析

```cpp
bool EBECudaAccelerator::ensureLoaded()
{
    if (available) return true;    // 已加载
    if (loadTried) return false;   // 失败过，不重试

    if (backendDisabledByEnv()) { ... return false; }   // 环境变量禁用

    lib = reinterpret_cast<void *>(libOpen("ebeCuda.dll"));
    if (lib == 0) { ... return false; }                 // DLL 不存在

    // 逐个取函数指针
    fnCreate = ... libSymbol(handle, "ebe_cuda_create") ...;
    fnBeginSolve = ... "ebe_cuda_begin_solve" ...;
    // ... 其余 6 个

    if (fnCreate == 0 || ... || fnDestroy == 0) { ... return false; }  // 符号缺失

    available = true;
    return true;
}
```

**关键坑：`FARPROC` → `void*` 的转换**（见第 9.1 节）。

### 6.4 `upload()`：封装 `ebe_cuda_create`

```cpp
bool EBECudaAccelerator::upload(int nDofIn, int nContribIn, ...)
{
    release();                       // 先释放旧问题
    if (!ensureLoaded()) return false;

    void *devProblem = 0;
    EbeCudaCreateFn create = (EbeCudaCreateFn)(uintptr_t)fnCreate;
    int rc = create(&devProblem, nDofIn, ..., msg, sizeof(msg));
    if (rc != 0 || devProblem == 0) { available = false; return false; }

    problem = devProblem;            // 保存句柄
    nDof = nDofIn; nContrib = nContribIn;
    uploaded = true;

    // 打印一次激活提示（含设备名）
    if (!activeReported) {
        ebe_cuda_device_name(...) → 设备名;
        opserr << "EBELinSOE: CUDA PCG backend active on " << device ...;
        activeReported = true;
    }
    return true;
}
```

其余 6 个方法（`beginSolve`/`pcgInit`/`pcgStep`/`trueResidual`/`getSolution`）结构完全一致，都是：

1. 检查 `available`、`problem`、参数非空；
2. 把 `fnXxx` 强转成函数指针类型并调用；
3. 失败则打印一次、`release()` + `available = false`，返回 `false`（触发上层回退 CPU）。

---

## 7. 求解器：GPU PCG 主循环

文件 `EBEPCGSolver.cpp`。

### 7.1 `solve()`：入口 + 回退逻辑

```cpp
int EBEPCGSolver::solve()
{
    // ... 前置检查 ...
    Vector& x = soe->solution;
    const Vector& b = soe->getB();
    x.Zero();

    // 优先走 GPU
    int gpuRc = solveOnGPU(b, x, n);
    if (gpuRc >= 0) return gpuRc;   // GPU 成功或给出确定结论，直接返回

    // gpuRc == -1：GPU 不可用，走下面的 CPU 实现（原逻辑）
    *r = b;
    // ... CPU 版 PCG 主循环 ...
}
```

**返回值约定**（`solveOnGPU` 的注释里写得很清楚）：

| 返回值 | 含义 |
|---|---|
| `-1` | GPU 路径不可用（无 DLL/无设备/上传失败/运行失败），**调用者必须跑 CPU** |
| `>= 0` | 求解结果码（`0` 成功，`-2/-3/-4` 与 CPU 路径相同的失败码） |

### 7.2 `solveOnGPU()`：GPU 版 PCG 主循环

```cpp
int EBEPCGSolver::solveOnGPU(const Vector& b, Vector& x, int n)
{
    if (!soe->ensureCudaUploaded()) return -1;   // 展平+上传，失败则回退

    EBECudaAccelerator& cuda = soe->cudaAccelerator();
    const double* bData = &(const_cast<Vector&>(b))(0);  // 取 b 的连续数组指针
    double* xData = &x(0);

    if (!cuda.beginSolve(bData, n)) return -1;   // 上传 b、清零 x

    double normB = b.Norm();                     // 主机算一次范数（便宜）
    if (normB == 0.0) { cuda.getSolution(xData, n); return 0; }

    double rho = 0.0;
    if (!cuda.pcgInit(&rho)) return -1;          // 初始化，得到初始 ρ
    if (!(rho > 0.0) || !std::isfinite(rho)) return -2;   // SPD 检查

    for (int k = 0; k < limit; ++k) {
        double denom, rnorm, rhoNew;
        if (!cuda.pcgStep(rho, &denom, &rnorm, &rhoNew)) return -1;

        if (!(denom > 0.0) || !std::isfinite(denom)) return -3;  // SPD 检查

        lastRelativeResidual = rnorm / residualScale;
        if (lastRelativeResidual <= tolerance) {
            // 真残差校验（GPU 上算）
            double trueNorm;
            cuda.trueResidual(&trueNorm);
            if (trueNorm / residualScale <= tolerance) {
                cuda.getSolution(xData, n);
                return 0;                        // 真正收敛
            }
            // 真残差不满足：罕见，回退 CPU 从当前 x 继续
            cuda.getSolution(xData, n);
            return -1;
        }

        if (!(rhoNew > 0.0) || !std::isfinite(rhoNew)) return -3;
        rho = rhoNew;
    }
    return -4;   // 不收敛
}
```

**与 CPU 版 PCG 的对照**：逻辑完全一致（同样的 SPD 检查、真残差校验、重启逻辑），只是把向量运算换成了 GPU 调用，把 `*r ^ *z`（点积）换成了 `pcgStep` 返回的标量。

---

## 8. 数据流全景：一次 solve 的完整旅程

以一次 Newton 迭代求解 `A·du = R` 为例，串起所有层：

```
【装配阶段】(每 Newton 迭代一次)
  integrator 调 addA(matrix, id, fact)
    → EBELinSOE::addA：深拷贝成 Contribution，设 cudaDirty=true
    → 重复，直到所有单元贡献都加入

【求解阶段】(每次 solve 一次)
  EBEPCGSolver::solve()
    → solveOnGPU()
      → ensureCudaUploaded()              [第一次或 cudaDirty 时]
          · 展平 contributions → slotOff/blkOff/msz/gidx/blk/fact
          · 组装预条件对角 → cudaDiag (1/A_ii)
          · cuda.upload(...)              [桥接层]
              → ebe_cuda_create(...)      [CUDA 层]
                  · cudaMalloc 显存、cudaMemcpy 上传、分配常驻向量
                  · 返回 EbeProblem* 句柄
      → cuda.beginSolve(b)                [上传 b、清零 x]
          → ebe_cuda_begin_solve(...)
      → cuda.pcgInit(&rho)                [r=b, z=M⁻¹r, ρ=r·z, p=z]
          → ebe_cuda_pcg_init(...)
      → 循环 k 次：
          cuda.pcgStep(rho, &denom, &rnorm, &rhoNew)
            → ebe_cuda_pcg_step(...)      [q=Ap→denom→x+=αp,r-=αq→rnorm→z→ρnew→p=z+βp]
            回传 denom/rnorm/rhoNew 三个标量给 CPU 判断
      → 收敛后 cuda.getSolution(x)
          → ebe_cuda_get_solution(...)    [下载 x]
    → 返回结果
```

**PCIe 传输量总结**：

| 阶段 | 传输内容 | 次数 |
|---|---|---|
| 装配后 | 单元矩阵 + 预条件对角（一次） | 每次装配 1 次 |
| 求解开始 | 右端项 b | 每次 solve 1 次 |
| 每次迭代 | 3 个标量（denom/rnorm/rhoNew） | 每次迭代 1 次 |
| 求解结束 | 解 x | 每次 solve 1 次 |

对比 CPU 方案的"每次迭代传 2 个 n 维向量"，这是数量级的改善。

---

## 9. 关键实现细节与坑

### 9.1 `FARPROC` → `void*` → 函数指针的转换（MinGW 经典坑）

在 Windows/MinGW 下，`GetProcAddress` 返回 `FARPROC`（函数指针类型），而函数指针**不能直接** `reinterpret_cast` 成 `void*`（C++ 标准不允许，MSVC 会警告，MinGW 可能报错）。

解决方法是**经 `uintptr_t` 中转**：

```cpp
// 存：函数指针 → uintptr_t → void*
fnCreate = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(
               libSymbol(handle, "ebe_cuda_create")));

// 取：void* → uintptr_t → 函数指针
EbeCudaCreateFn create = reinterpret_cast<EbeCudaCreateFn>(
                             reinterpret_cast<uintptr_t>(fnCreate));
```

这也是为什么 `EBECudaAccelerator` 把函数指针存成 `void*` 而不是直接存函数指针类型——避免头文件依赖 `windows.h`，同时用 `uintptr_t` 兜底保证可移植。

### 9.2 `Vector` 的 const 访问符返回 `double`（值），不是 `double&`

OpenSees 的 `Vector::operator()(int) const` 返回 `double`（按值），而非 `const double&`。所以：

```cpp
const Vector& b = ...;
const double* bData = &b(0);   // 编译错误：b(0) 是临时值，不能取地址
```

**修复**：用 `const_cast` 选非 const 重载（返回 `double&`）：

```cpp
const double* bData = &(const_cast<Vector&>(b))(0);
```

### 9.3 预条件器：CPU 与 GPU 的一致性

CPU 版 `applyPreconditioner` 是**加性 Jacobi**（共享自由度把每个单元的 `1/d_ii` 加起来）。GPU 版必须保持一致：

- `ensureCudaUploaded` 里先把局部对角 `fact * a_ii` 累加进 `diagSum[g]`（组装全局对角），
- 再取倒数得 `cudaDiag[g] = 1/A_ii`，
- GPU 内核 `vecPrecondKernel` 直接 `z = r / diag`（逐点除法）。

两者在数学上等价，但要**小心负对角/零对角**：都钳位到 1.0，避免 NaN 传播。

### 9.4 `__restrict__` 关键字

内核参数大量使用 `__restrict__`，提示编译器"这些指针不别名"，允许更激进的优化（尤其是 `ebeSpmvKernel` 里多个数组指针）。这是性能优化，不影响正确性。

### 9.5 归约的 pinned memory + 高频 memcpy

每次迭代要回传 2~3 个标量，用的是 `cudaMemcpy` 到 `cudaMallocHost` 分配的 pinned 内存。pinned 内存拷贝比普通内存快（走 DMA），且是**同步阻塞**的，天然保证归约结果可用后再继续。

### 9.6 `activeReported` / `failureReported`：一次性诊断

两个全局 `bool` 保证诊断信息**只打印一次**（否则每次 PCG 迭代都会刷屏）。

### 9.7 真残差重启的简化处理

当递归残差收敛但真残差 `‖b-Ax‖` 不满足时，标准 PCG 应该用真残差重启搜索方向继续迭代。GPU 版这里**简化为回退 CPU**（`return -1`），因为这条路径极罕见，且回退后 CPU 会从当前 `x` 继续，正确性不受影响。

---

## 10. 图着色优化：消除 atomicAdd

### 10.1 问题：为什么 `atomicAdd` 是瓶颈

在原始的 `ebeSpmvKernel` 里，每个单元算完一行点积后，用 `atomicAdd(&ap[g[i]], fc * sum)` 把结果**散点累加**回全局向量 `ap`。

**根本矛盾**：EBE 方法里，多个相邻单元共享同一个节点（因此共享同一个全局自由度 `g`）。在 3D 八节点六面体（`stdBrick`）规则网格里，**一个内部节点被 8 个单元共享**。当这 8 个单元被不同的线程块并行处理时，它们会**同时**对 `ap[g]` 做 `atomicAdd`，产生严重的**原子写冲突（atomic contention）**。

原子操作是 GPU 上最慢的写模式：
- 硬件需要串行化对同一地址的并发写（内存仲裁器排队）；
- 冲突越密集，退化为"串行写"的程度越严重；
- 3D brick 的 8 重共享意味着每个 DOF 平均要串行化 8 次原子写。

这正是着色前 GPU 版 EBE-PCG 比 CPU 慢 4~9% 的**头号原因**（在 RTX 3060 Laptop 的 FP64 被硬件阉割的背景下，原子写冲突进一步放大了劣势）。

### 10.2 理论基础：图着色（Graph Coloring）

#### 核心思想

把"哪个贡献能安全并行写"这个问题，建模成一个**图着色问题**：

1. **构造冲突图** `G = (V, E)`：
   - 顶点 `V` = 每个贡献（单元）一个顶点；
   - 边 `E` = 两个贡献**共享至少一个全局自由度**时，在它们之间连一条边（即它们"冲突"，不能同时写同一个 `ap[g]`）。

2. **着色**：给每个顶点分配一个**颜色**，使得任何一条边的两个端点颜色不同。

3. **性质**：**同色的贡献之间没有边，即它们互不共享自由度**。因此同色贡献可以完全并行地对 `ap` 做**普通写**（非原子），不存在数据竞争。

4. **执行**：按颜色顺序依次处理——同一颜色的贡献并行算 + 普通写，颜色之间用一次内存屏障（kernel launch 边界天然提供）隔开。

#### 为什么 3D brick 的颜色数很小

对于规则六面体网格，冲突图的**色数（chromatic number）下界 = 最大团大小**。一个内部节点被 8 个单元共享，这 8 个单元两两冲突，构成一个大小为 8 的**团（clique）**，所以至少需要 8 种颜色。反过来，一个良好的着色算法通常能用接近下界的颜色数完成——**对 brick 网格，颜色数 ≈ 8~9**。

这意味着：原本 15625 个单元需要互相原子竞争，现在只需**按 8~9 个颜色分 8~9 批**，每批内部无冲突、可全并行。原子操作被彻底消除。

#### 与通用图着色问题的关系

- 这是图论中经典的**顶点着色问题**（vertex coloring），求最小色数是 NP 难的；
- 实际用的是**贪心着色**启发式（见 10.4），能得到接近最优的结果；
- 在稀疏矩阵计算领域，这正是经典的 **"染色 SpMV / colored SpMV"** 技术（常用于多核 CPU 和 GPU 上消除 EBE / 有限元装配的写冲突）。

### 10.3 实现架构：三层分工

着色信息贯穿三个文件，与原有的数据流保持一致：

```
EBELinSOE.cpp  ── buildColoring()  主机端贪心着色 → cudaColorOf[] + cudaNColors
      │  (随拓扑一起，在 ensureCudaUploaded 里计算一次)
      ▼
EBECudaAccelerator.cpp  ── upload(..., colorOf, nColors)  桥接层透传
      ▼
EBECudaKernels.cu  ── ebe_cuda_create(..., colorOf, nColors)
                          · 上传 dColorOf
                          · 桶排序构建 dColorStart[] / dColorIds[]
                          · 存主机副本 hColorStart
                       launchColoredSpmv()  按颜色逐批 launch 无原子内核
```

关键点：**着色只依赖拓扑**（哪些贡献共享自由度），不依赖矩阵数值。因此着色在"拓扑展平"时一起算，走 `cudaDirty` 的同一触发路径；拓扑不变时（增量更新 `updateValues`）无需重算颜色。

### 10.4 代码实现

#### (1) 主机端贪心着色 `EBELinSOE::buildColoring()`

**核心数据结构 `cudaColorOf`**：

```cpp
std::vector<int> cudaColorOf;   // 长度 = nContrib（贡献/单元总数）
```

- **索引** = 单元编号，即第 `i` 个贡献（`contributions` 数组的顺序，`0 ~ nContrib-1`）；
- **值** = 该单元被分配到的**颜色号**（`0 ~ cudaNColors-1`）。

即 `cudaColorOf[i] = c` 表示「第 i 号单元属于颜色 c」。初始值为 `-1`（未着色）。着色完成后，`cudaNColors` 记录颜色总数（= 最大颜色号 + 1）。

> 注意区分它和后续桶排序产物的方向：`cudaColorOf` 是「**单元 → 颜色**」的映射；而 GPU 侧真正用于 SpMV 的 `dColorStart[]` / `dColorIds[]` 是「**颜色 → 该颜色的单元列表**」，两者数据同源、方向相反。

```cpp
void EBELinSOE::buildColoring()
{
    const int nC = contributions.size();
    cudaColorOf.assign(nC, -1);
    cudaNColors = 0;
    if (nC == 0) return;

    // 1. 建冲突图：dof -> 引用它的贡献列表
    std::unordered_map<int, std::vector<int>> dofUsers;
    for (int c = 0; c < nC; ++c)
        for (int k = 0; k < contributions[c].activeGlobal.size(); ++k)
            dofUsers[contributions[c].activeGlobal[k]].push_back(c);

    //    每个 DOF 的 >=2 个引用者两两冲突，加入邻接表
    std::vector<std::vector<int>> adj(nC);
    for (auto &kv : dofUsers) {
        auto &users = kv.second;
        if (users.size() < 2) continue;
        std::sort(users.begin(), users.end());
        users.erase(std::unique(users.begin(), users.end()), users.end());
        for (int a = 0; a < users.size(); ++a)
            for (int b = a + 1; b < users.size(); ++b) {
                adj[users[a]].push_back(users[b]);
                adj[users[b]].push_back(users[a]);
            }
    }
    //    邻接表去重
    for (int c = 0; c < nC; ++c) {
        std::sort(adj[c].begin(), adj[c].end());
        adj[c].erase(std::unique(adj[c].begin(), adj[c].end()), adj[c].end());
    }

    // 2. 贪心最小可用色，按度降序（高度数顶点先着色，颜色更少）
    std::vector<int> order(nC);
    for (int c = 0; c < nC; ++c) order[c] = c;
    std::sort(order.begin(), order.end(),
              [&](int a, int b){ return adj[a].size() > adj[b].size(); });

    std::vector<char> used(nC, 0);
    int maxColor = 0;
    for (int c : order) {
        for (int nb : adj[c]) if (cudaColorOf[nb] >= 0) used[cudaColorOf[nb]] = 1;
        int color = 0;
        while (color < nC && used[color]) ++color;   // 最小可用色
        cudaColorOf[c] = color;
        if (color > maxColor) maxColor = color;
        for (int nb : adj[c]) if (cudaColorOf[nb] >= 0) used[cudaColorOf[nb]] = 0;
    }
    cudaNColors = maxColor + 1;
}
```

**执行逻辑**：
1. 用哈希表 `dofUsers` 把每个全局自由度映射到引用它的贡献列表（O(Σm) 时间）；
2. 同一 DOF 的多个引用者两两连边，构建冲突图的邻接表；
3. 按**度降序**给贡献排序（贪心着色的经典优化——高度数顶点先上色，能显著减少颜色数）；
4. 依次给每个贡献分配**最小可用颜色**（邻居未使用的最小颜色号）。

#### (2) CUDA 侧：上传 + 桶排序构建颜色分组

`ebe_cuda_create` 收到 `colorOf` 后，在主机端做一次**桶排序**，把贡献按颜色归组：

```cpp
// 计数 → 前缀和 → 散列，得到按颜色分组的 colorIds + colorStart
std::vector<int> colorStart(nColors + 1, 0);
for (int c = 0; c < nContrib; ++c) colorStart[colorOf[c] + 1]++;
for (int col = 0; col < nColors; ++col) colorStart[col + 1] += colorStart[col];
std::vector<int> colorIds(nContrib);
std::vector<int> fill = colorStart;
for (int c = 0; c < nContrib; ++c) colorIds[fill[colorOf[c]]++] = c;

prob->hColorStart = colorStart;              // 存主机副本
// cudaMemcpy 上传 dColorStart / dColorIds / dColorOf
```

**桶排序三段式详解**：这是 counting sort 的变体，目的把「单元 → 颜色」的映射（`colorOf`）改写成「颜色 → 单元列表」（`colorStart` + `colorIds`）。设 5 个单元、3 个颜色，`colorOf = [1, 2, 2, 0, 1]`（单元 0=色1、1=色2、2=色2、3=色0、4=色1）：

1. **计数（counting）**：`colorStart[colorOf[c] + 1]++`。遍历每个单元，在「它颜色对应位置 +1 的那一格」计数。注意 **+1 错位**——颜色 0 的计数存进下标 1、颜色 1 存进下标 2……是为下一步前缀和预留。本步结束后 `colorStart = [0, 1, 2, 2]`。

2. **前缀和（prefix sum）**：`colorStart[col+1] += colorStart[col]`。从左到右累加，把「计数」变成「起始偏移」。本步结束后 `colorStart = [0, 1, 3, 5]`，含义变为：颜色 0 从下标 0 开始、颜色 1 从下标 1 开始、颜色 2 从下标 3 开始，末尾 `5` 是哨兵（= nContrib）。

3. **散列填充（scatter）**：`colorIds[fill[colorOf[c]]++] = c`。遍历每个单元，按它的颜色把单元号放进 `colorIds` 对应区间，游标 `fill` 后移一位。本步结束后 `colorIds = [3, 0, 4, 1, 2]`。

最终读出：颜色 0 = {单元 3}，颜色 1 = {单元 0, 4}，颜色 2 = {单元 1, 2}。

两个关键点：

- **`fill = colorStart` 为何要拷贝一份？** 填充时游标 `fill` 会不断 `++` 后移，若直接改 `colorStart` 就会丢失「每个颜色起始位置」这个最终结果，所以要复制一份当临时游标。
- **第一步为何 `+1` 错位？** 让前缀和后颜色 0 的起始位置正好是 0（而非颜色 0 自己的个数），各颜色区间才能无缝衔接。

#### (3) 无原子 SpMV 内核 `ebeSpmvColorKernel`

```cpp
__global__ void ebeSpmvColorKernel(const double *blk, const int *gidx,
                                   const int *slotOff, const int *blkOff,
                                   const int *msz, const double *fact,
                                   const double *p, double *ap,
                                   const int *colorIds, int colorStart, int colorEnd)
{
    for (int idx = colorStart + blockIdx.x; idx < colorEnd; idx += gridDim.x) {
        const int c = colorIds[idx];
        const int m = msz[c];
        if (m <= 0) continue;
        const double *A = blk + blkOff[c];
        const int *g = gidx + slotOff[c];
        const double fc = fact[c];
        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            const double *row = A + (long long)i * m;
            double sum = 0.0;
            for (int j = 0; j < m; ++j) sum += row[j] * p[g[j]];
            ap[g[i]] += fc * sum;    // 普通写！同色贡献无共享 DOF
        }
    }
}
```

与 `ebeSpmvKernel` 的唯一实质区别：**`atomicAdd` → 普通 `+=`**。安全性由"同色无共享 DOF"保证。

**线程分工与 grid 大小**：

内核采用**两级并行**映射——**一个 block 处理一个单元（贡献），一个 thread 处理该单元刚度块的一行（一个自由度）**：

| 层级 | 数量 | 负责什么 |
|------|------|---------|
| block | nElem 个（= 该颜色组的单元数） | 算一个单元的 m×m 刚度块 |
| thread | 每 block `kThreadsPerBlock`（256）个 | 算该单元的一行 × 向量 p 的内积 |

逐段看内核：

1. **定位单元**：`for (idx = colorStart + blockIdx.x; idx < colorEnd; idx += gridDim.x)`。因为 `gridDim.x == nElem`，步长 `+= gridDim.x` 使该 for 循环**每个 block 恰好只执行一次**——block `blockIdx.x` 处理 `colorIds[idx]` 这一个单元。这样"一个 block = 一个单元"的边界干净清晰。

2. **取单元数据**：`A = blk + blkOff[c]` 指向该单元 m×m 块起始，`g = gidx + slotOff[c]` 指向它的全局自由度编号表。

3. **线程并行算各行**：`for (i = threadIdx.x; i < m; i += blockDim.x)`——线程 `threadIdx.x` 负责第 `threadIdx.x`、`threadIdx.x+256`、… 行。每行做一次内积 `sum = Σ row[j]·p[g[j]]`，结果 `fc·sum` 用**普通写**累加到全局结果 `ap[g[i]]`。

以 8 节点 brick（m=24）为例：假设某颜色组有 100 个单元，则 `<<<100, 256>>>` 启动 100 个 block，每个 block 256 线程。线程 0~23 各算一行，线程 24~255 因 `i≥m` 空转。

**线程利用率问题（真实瓶颈）**：

"一个 block = 一个单元、一行 = 一个线程"的设计，**为逻辑清晰付出了线程利用率低下的代价**。因为每个 block 固定开 `kThreadsPerBlock = 256` 个线程，而单元自由度 `m` 通常远小于 256——只有 `threadIdx.x < m` 的线程会进入 `for (i = threadIdx.x; i < m; ...)` 循环体干活，其余 `256 - m` 个线程一进来就 `i≥m` 直接退出、空转。

不同单元类型的浪费程度：

| 单元类型 | m（自由度） | 活跃线程 | 空转线程 | 块内利用率 |
|---------|-----------|---------|---------|-----------|
| 8 节点 brick（3D） | 24 | 24 | 232 | **9.4%** |
| 4 节点 quad（2D） | 8 | 8 | 248 | **3.1%** |
| 杆单元（2 节点） | 6 | 6 | 250 | **2.3%** |

也就是说，GPU 上 **90% 以上的线程被白开**（占据 SM 的 warp 槽位却不做事）。这是继 FP64 阉割之后，GPU 加速比只到 2~3 倍而非几十倍的**第二大瓶颈**。

不过要客观看待两点：

1. **正确性不受影响**——空转线程只是浪费算力，不产生错误结果；
2. **GPU 靠 block 数量部分掩盖了单 block 的低利用率**——只要单元数够多，总活跃线程数 = 单元数 × m 依然能把 SM 填满，只是"填满的方式"是堆 block 数、而非提高单 block 内部效率。

若后续要进一步提升线程利用率，可选方向：

- **一个 warp（32 线程）一个单元**：把 block 大小降到 32，m=24 的 brick 利用率可从 9.4% 提到 75%；
- **一个 block 处理多个单元**：让 256 个线程分摊到约 10 个 24-DOF 单元上，线程几乎全忙（但需重写线程→(单元,行) 的映射，复杂度上升）。

**为什么 grid 大小 = 单元数（nElem）？**

1. **并行度最高**：一个 block 一个单元，nElem 个单元就有 nElem 个 block，能充分填满 GPU 的多个 SM；
2. **无需原子操作**：同一单元的不同行由**同一 block 的不同线程**算，写的是不同 `ap[g[i]]`；而**同色单元之间不共享自由度**（着色的保证），不同 block 写的位置也不冲突——这正是普通 `+=` 能替代 `atomicAdd` 的根基。

而外层 `launchColoredSpmv` 按颜色循环 launch，是因为**不同颜色的单元可能共享自由度**，必须串行；单次 launch 内部（同色）才能安全并行。

#### (4) 按颜色逐批 launch `launchColoredSpmv()`

```cpp
void launchColoredSpmv(EbeProblem *prob, const double *p, double *ap)
{
    for (int col = 0; col < prob->nColors; ++col) {
        const int start = prob->hColorStart[col];
        const int end   = prob->hColorStart[col + 1];
        const int nElem = end - start;
        if (nElem <= 0) continue;
        // 每个贡献一个 block，保持高占用率
        ebeSpmvColorKernel<<<nElem, kThreadsPerBlock>>>(
            prob->dBlk, prob->dGidx, prob->dSlotOff, prob->dBlkOff,
            prob->dMsz, prob->dFact, p, ap, prob->dColorIds, start, end);
    }
}
```

**颜色间的同步**由 kernel launch 边界天然提供（CUDA 保证同一流中前一个 kernel 完成后，后一个才启动）。因此无需 `__syncthreads` 或 grid sync——每个颜色一个 launch，串行执行，同色内部并行。

### 10.5 性能瓶颈与优化方向

图着色消除了 `atomicAdd` 这一**写冲突**瓶颈，让 GPU 反超 CPU（2.2~2.8×）。但仍有几重瓶颈限制着加速比，按"是否已被解决"分类如下。

#### (A) 已解决：atomicAdd 散点写冲突

- **问题**：`ebeSpmvKernel` 里每个单元块对共享 DOF 做 `atomicAdd` 散点累加。3D brick 中每个节点被 8 个单元共享，原子写冲突严重——GPU 上最慢的写模式。
- **根因**：相邻单元共享全局自由度，无保护地并行写必然数据竞争。
- **量化**：5w 模型下着色前 GPU 反而比 CPU 慢 4~9%。
- **优化方向**：图着色分组（本节已实现）——同色单元无共享 DOF，改用普通写，彻底消除原子操作。

#### (B) 未解决：块内线程利用率低

- **问题**：`ebeSpmvColorKernel` 固定每 block 开 256 线程，但单元自由度 `m` 通常远小于 256，`256 - m` 个线程空转。
- **根因**："一行 = 一个线程"的设计为逻辑清晰牺牲了线程利用率。
- **量化**：8 节点 brick（m=24）利用率仅 9.4%；quad（m=8）3.1%；杆单元（m=6）2.3%。
- **影响**：GPU 上 90%+ 线程白开，是继 FP64 阉割后的第二大瓶颈。
- **优化方向**：一个 warp（32 线程）一个单元（利用率 9.4%→75%）；或一个 block 处理多个单元（线程几乎全忙，但需重写线程→(单元,行) 映射）。

#### (C) 未解决：FP64 硬件阉割（最根本，代码无法解决）

- **问题**：RTX 3060 Laptop 的 FP64 吞吐只有 FP32 的 **1/64**，而 EBE-PCG 全用 `double`。
- **根因**：消费级 GPU（GeForce）刻意阉割双精度算力，256 个 FP32 核心里只有 4 个在做 FP64。
- **量化**：理论算力优势在双精度问题上被砍到 1/64，这是 GPU 慢于 CPU 的**头号原因**。
- **优化方向（唯一能突破硬件墙的手段）**：
  - **纯 FP32**：精度 ~1e-7，对多数工程问题够用，但不满足当前 1e-10 收敛判据；
  - **混合精度（推荐）**：主迭代用 FP32、残差用 FP64 周期性修正（类似 NVIDIA AmgX），精度保持 1e-10 量级同时享受 FP32 吞吐；
  - 代价：需改 kernel 数据类型 + 加残差修正逻辑，改动较大。

#### (D) 未解决：每步点积同步开销

- **问题**：`pcgStep` 每步有 3 次点积（denom、rnorm、rhoNew），各做一次 `cudaMemcpy DeviceToHost` 回传标量，末了还有一次 `cudaDeviceSynchronize()`。
- **量化**：~500 次迭代 = 1500 次 PCIe 往返 + 500 次全同步，累计开销可观。
- **优化方向**：
  - **点积合并**：把 `denom = p·q` 和 `rnorm = ‖r‖²` 合成一次 kernel 一次归约（长度 2 的归约数组），减少一半归约启动与回传；
  - **CUDA Graph**：把每步固定 kernel 序列捕获成图，消除逐个 launch 的开销与隐式同步点；
  - **异步流水**：`cudaMemcpyAsync` + 双缓冲，让标量回传与下一轮 SpMV 重叠。

#### (E) 未解决：Jacobi 预条件太弱（间接瓶颈）

- **问题**：当前用对角 Jacobi 预条件，收敛慢、迭代次数多（5w 模型约 ~500 次）。
- **影响**：迭代次数每减一半，总时间近乎减半。
- **优化方向**：更强的预条件子能显著减少迭代次数，但对 GPU 而言**多项式预条件子（Polynomial preconditioner）**最佳——它本质就是几次 SpMV，天然适合并行；而 SSOR/IC(0) 本身计算更重、更难并行，未必划算。

> 优先级建议：**方案 B（一个 warp 一个单元）+ D 的点积合并** 是低风险纯增益；若要突破硬件墙实现数倍加速，只有 **C 的混合精度**。

### 10.6 两个踩过的坑

1. **device 指针在主机端误解引用（段错误）**：初版 `launchColoredSpmv` 直接写 `prob->dColorStart[col]`，但 `dColorStart` 是**显存指针**，主机端解引用直接段错误。修复：加一个主机副本 `hColorStart`（`std::vector<int>`），launch 循环读主机副本，`dColorStart` 只传给内核用。

2. **并行度坍缩（性能退化 7.5 倍）**：初版按 `(nElem + 255) / 256` 算 block 数，导致每个颜色只有几个 block，GPU 并行度从 15625 骤降到几十，严重串行化。修复：**每个贡献一个 block**（`nElem` 个 block），与着色前的 `ebeSpmvKernel`（`nContrib` 个 block）保持一致的并行度。

### 10.7 实测效果

在 RTX 3060 Laptop（sm_86，FP64 被硬件阉割）上，3D stdBrick 立方体模型：

| 规模 | 网格 | GPU（着色后）| CPU 串行 | GPU 加速比 |
|------|------|-------------|---------|-----------|
| 5 万 | 25×25×25 (50700 方程) | ~1750ms | ~3860ms | **2.2×** |
| 15 万 | 36×36×36 (147852 方程) | ~5700ms | ~16000ms | **2.8×** |

位移结果与着色前完全一致（无任何数值误差），但 GPU 从"比 CPU 慢 4~9%"反转为"快 2.2~2.8 倍"，且规模越大加速越明显（原子写冲突随规模加剧，着色收益越大）。

---

## 11. 构建与运行

### 11.1 构建命令

```bash
cd D:/feng/workspace/OpenSeesPlayer/build-mingw
cmake ..                                        # 配置（首次/改 CMakeLists 后）
cmake --build . --target OpenSees --parallel 8  # 编主程序 + ebeCuda.dll
```

`ebeCudaBackend` 是 `ALL` 目标（`add_custom_target(ebeCudaBackend ALL ...)`），会自动随整体构建触发，**无需单独调 nvcc**。

### 11.2 CMake 关键配置（`CMakeLists.txt` 第 125~211 行）

| 项 | 值/作用 |
|---|---|
| `OPS_ENABLE_CUDA_EBE` | 开关，默认 `ON` |
| `OPS_CUDA_ARCH` | `sm_86`（RTX 3060 的架构） |
| nvcc 查找 | `find_program(NVCC_EXECUTABLE nvcc)` |
| MSVC 定位 | `vswhere` 找 VS 安装路径 + glob 最新工具集 |
| SDK 定位 | 依次试 `$ENV{WindowsSdkDir}`、`C:/.../Windows Kits/10`、**`D:/Windows Kits/10`**（本机 SDK 在 D 盘） |

nvcc 最终命令：

```
nvcc -ccbin <MSVC>/bin/Hostx64/x64 -shared -arch=sm_86 -cudart static \
     -Xcompiler "/MT" -o ebeCuda.dll EBECudaKernels.cu
```

- `-cudart static`：静态链接 CUDA runtime，DLL 只依赖驱动。
- `-Xcompiler "/MT"`：MSVC host pass 用静态 CRT，避免与 MinGW 的 CRT 冲突。

### 11.3 运行与验证

```bash
# 跑 EBE 测试（GPU 版，默认）
./build-mingw/OpenSees.exe tests/ebe_pcg_static.tcl
# 输出含：EBELinSOE: CUDA PCG backend active on NVIDIA GeForce RTX 3060 ...

# 强制 CPU 对比
OPENSEES_EBE_CUDA=0 ./build-mingw/OpenSees.exe tests/ebe_pcg_static.tcl
# 输出含：... using the CPU path

# 全部测试
ctest --test-dir build-mingw --output-on-failure -R 'ebe-pcg-'
```

**环境变量 `OPENSEES_EBE_CUDA`**：设成 `0`/`off`/`false`/`no`（首字符匹配）即禁用 GPU，用于 A/B 对比。

### 11.4 判断跑的是 GPU 还是 CPU

看输出第一行诊断：

| 输出 | 含义 |
|---|---|
| `CUDA PCG backend active on <设备名>` | **GPU 版** |
| `using the CPU path` | **CPU 版**（含 disabled/not found/upload failed 等前缀说明原因） |

---

## 附：完整调用关系速查表

| 求解器（.cpp）调用 | 桥接层方法 | CUDA 导出函数 | 主要内核 |
|---|---|---|---|
| `ensureCudaUploaded()` | `upload()` | `ebe_cuda_create` | （`cudaMalloc`/`cudaMemcpy`） |
| — | `release()` | `ebe_cuda_destroy` | （`cudaFree`） |
| `beginSolve` | `beginSolve()` | `ebe_cuda_begin_solve` | `vecZeroKernel` |
| `pcgInit` | `pcgInit()` | `ebe_cuda_pcg_init` | `vecCopyKernel`、`vecPrecondKernel`、`vecDotKernel` |
| `pcgStep` | `pcgStep()` | `ebe_cuda_pcg_step` | `ebeSpmvColorKernel`、`vecAxpyKernel`、`vecDotKernel`、`vecNorm2Kernel`、`vecPrecondKernel` |
| 真残差 | `trueResidual()` | `ebe_cuda_true_residual` | `ebeSpmvColorKernel`、`vecAxpyKernel`、`vecNorm2Kernel` |
| `getSolution` | `getSolution()` | `ebe_cuda_get_solution` | （`cudaMemcpy` DtoH） |

---

## 一句话总结

`.cu` 里用 `extern "C" + __declspec(dllexport)` 导出纯 C 函数；MinGW 侧的 `EBECudaAccelerator` 用 `LoadLibraryA` + `GetProcAddress` 动态加载它们并封装成 C++ 方法；`EBEPCGSolver::solveOnGPU` 用这些方法跑完整 PCG 循环，向量全程驻留显存、每次迭代只回传 3 个标量；任何一步失败都静默回退 CPU 路径。SpMV 的核心热内核 `ebeSpmvKernel` 的 `atomicAdd` 散点累加瓶颈，已通过**图着色**（`buildColoring` + `ebeSpmvColorKernel`）消除——同色单元无共享自由度、改用普通写，GPU 相对 CPU 从"慢 4~9%"反转为"快 2.2~2.8 倍"。
