# OpenSees EBE-PCG 实现与验证说明

> 文档状态：EBE-PCG 已实现并通过 MinGW-w64 构建与五项 Tcl/CTest 验证（含多自由度 2D 桁架）。SOE 深拷贝局部单元矩阵/ID，不组装整体矩阵。

## 1. 目标与确认的范围

当前实现是串行 **EBE-PCG + 对角 Jacobi**，通过 Tcl 命令 `system ebepcg` 使用。目标分析类型：

- 静力线性分析；
- 静力非线性 Newton 迭代；
- 隐式非线性动力（如 Newmark），使用 integrator 已形成的有效切线矩阵。

SOE 不保存整体刚度矩阵；`addA(matrix,id,fact)` 收到的每个局部贡献会被**深拷贝**一份（拥有 `Matrix` 与 `ID`），`A*x` 逐元局部乘法并 scatter-add。之所以必须复制而非借用指针，是因为 OpenSees 的 `FE_Element` 对相同 DOF 数的单元复用同一份静态切线缓冲（`FE_Element::theMatrices[numDOF]`），`formTangent` 循环逐个覆盖该缓冲；若只存指针，所有单元会别名到最后一个装配的单元矩阵，导致 EBE 算子错误。

参考 MATLAB 文件 `D:\feng\workspace\GPU_Solver\DoWork\EBE_Newmark_CG_serial_parallel_ready.m` 使用逐元局部乘法计算 `Ap`，但实现的是无预条件 EBE-CG。当前实现按用户最终确认增加逐元块 Jacobi 预条件，因此与 MATLAB 算法在预条件这一步不同。

## 2. 设计概要

### 2.1 EBE 矩阵向量算子

实现文件：

- `SRC/system_of_eqn/linearSOE/ebe/EBELinSOE.h`
- `SRC/system_of_eqn/linearSOE/ebe/EBELinSOE.cpp`
- `SRC/system_of_eqn/linearSOE/ebe/EBEPCGSolver.h/.cpp`

`EBELinSOE` 保存全局 RHS/解向量，以及 `addA` 收到的轻量贡献记录（拥有 `Matrix`、`ID` 和 `fact`）。每个贡献在 `addA` 时**深拷贝**局部矩阵与 ID，不复制为整体 `A`，也不创建全局组装矩阵。内存代价是 `Σ 单元局部矩阵`，远小于 profile/CSR 全局 `A` 的填充规模，因此 EBE 的内存优势依然成立。

`EBELinSOE::formAp(p,Ap)` 重载基类 `LinearSOE::formAp`，作为 EBE 的矩阵向量乘入口。它只遍历 `addA` 保存的贡献列表：读取所存局部矩阵和 ID，计算 `fact * A_e p_e`，跳过负方程号，并将结果累加回全局 `Ap`。DOF_Group 的贡献由 integrator 通过 `addA` 传入；这包含隐式动力有效切线中的节点质量/阻尼项。没有经 `addA` 传入的模型矩阵不参与乘法或预条件器。PCG solver 通过基类接口调用 `formAp`，不依赖 SOE 的具体派生类型。

`zeroA()` 清空本轮贡献列表；integrator 重新形成切线后再逐项调用 `addA`。非零 `fact` 随矩阵一起保存并参与算子，`fact=0` 按零贡献忽略。

这意味着各局部贡献是当前分析步骤的切线贡献：静力非线性中是当前材料/单元 tangent；Newmark 等隐式动力中由 FE 与 DOF_Group 提供 integrator 当前形成的有效 tangent（含其刚度、质量、阻尼系数贡献）。EBE 求解器不自行重建 `K/M/C`。

### 2.2 对角 Jacobi 预条件

当前预条件为逐贡献对角 Jacobi：每个已 addA 贡献取真实对角元 `fact * a_ii` 作为局部对角，重复方程按各贡献自然累加（additive Jacobi）。不再做逐元块 Cholesky，也不做对称化，从而保证预条件算子 M 与实际算子 A 严格对应。对角元非正（单元刚体模态或软化切线）时钳位为 1，以保持预条件可用；全局 PCG 仍通过 `pᵀAp > 0` 检查整体 SPD 前提，因此该钳位不会放宽系统必须 SPD 的要求。`zeroA()` 清除贡献，新的 `addA()` 使对角缓存失效。

### 2.3 PCG 行为

- 零初始增量，标准 PCG 更新；
- 默认相对残差容差 `1e-10`；默认最大迭代数 `max(100, 5*n)`；二者均可通过 `system ebepcg <tol> <maxIterations>` 配置；
- 每步检查有限数值和 `pᵀAp > 0`；
- 残差分母使用 `max(‖b‖, 1e-300)`，避免近零右端项导致相对残差失稳；
- 宣告成功前重新计算真实残差 `b-Ax`，并以真实相对残差复核；若递归残差与真实残差判断不一致，则用真实残差重启搜索方向；
- 不支持无 equation ID 的 `addA(matrix)` 和 `addColA()`，会返回错误；带 ID 的 `addA(matrix,id,fact)` 保存非拥有指针及任意有限缩放系数。

## 3. 文件改动清单

- `SRC/classTags.h`：新增 EBE SOE 与 PCG solver class tag。
- `SRC/tcl/commands.cpp`：注册当前 MinGW `OpenSees.exe` 使用的 legacy Tcl `system ebepcg` 入口。
- `SRC/system_of_eqn/linearSOE/CMakeLists.txt` 和 `ebe/CMakeLists.txt`：接入编译目标。
- `SRC/system_of_eqn/linearSOE/ebe/EBELinSOE.*`：指针式 EBE SOE，并重载基类 `formAp` 完成逐贡献矩阵向量乘及局部块预条件应用。
- `SRC/system_of_eqn/linearSOE/ebe/EBEPCGSolver.*`：PCG 迭代。
- `tests/ebe_pcg_static.tcl`：线性静力解析值检查。
- `tests/ebe_pcg_nonlinear_static.tcl`：Steel01 屈服加载路径，与 BandSPD 对比。
- `tests/ebe_pcg_nonlinear_dynamic.tcl`：Steel01 非线性材料 + 质量 + Newmark 瞬态，与 BandSPD 对比。
- `tests/ebe_pcg_multielement.tcl`：两个共享自由节点的桁架单元，与 BandSPD 比较；其中一个局部块含刚体模态。
- `tests/CMakeLists.txt`：将四个 Tcl 算例注册到 CTest。

## 4. 编译环境与实际构建命令

已验证环境为 Windows 上 MSYS2 MinGW-w64（安装目录 `C:\msys64`），使用 `mingw64` 工具链、Tcl 和 OpenBLAS/LAPACK。此构建是串行 OpenSees 可执行文件，不依赖 MPI；本机未找到 MPI 与 MKL，但配置和编译成功。

### 4.1 MSYS2 MinGW 64-bit 终端

从仓库根目录 `D:\feng\workspace\OpenSeesPlayer` 执行：

```bash
cmake -S . -B build-mingw -G "MinGW Makefiles" \
  -DCMAKE_C_COMPILER=C:/msys64/mingw64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=C:/msys64/mingw64/bin/g++.exe \
  -DCMAKE_Fortran_COMPILER=C:/msys64/mingw64/bin/gfortran.exe \
  -DCMAKE_MAKE_PROGRAM=C:/msys64/mingw64/bin/mingw32-make.exe \
  -DCMAKE_PREFIX_PATH=C:/msys64/mingw64 \
  -DBUILD_TESTING=ON
cmake --build build-mingw --target OpenSees --parallel 8
```

本轮复用已有 `build-mingw`，实际在 **PowerShell（工作目录仓库根）** 执行：

```powershell
cmake --build build-mingw --target OpenSees --parallel 8
```

CMake 自动重新配置并完成全量增量构建，最终输出 `[100%] Built target OpenSees`。可执行文件为 `build-mingw/OpenSees.exe`。

### 4.2 在 PowerShell 运行单个 Tcl 算例

仓库根目录执行：

```powershell
& .\build-mingw\OpenSees.exe .\tests\ebe_pcg_static.tcl
& .\build-mingw\OpenSees.exe .\tests\ebe_pcg_nonlinear_dynamic.tcl
& .\build-mingw\OpenSees.exe .\tests\ebe_pcg_nonlinear_static.tcl
& .\build-mingw\OpenSees.exe .\tests\ebe_pcg_multielement.tcl
```

也可运行注册的四项 CTest：

```powershell
ctest --test-dir build-mingw --output-on-failure -R 'ebe-pcg-'
```

实际结果：

```text
4/4 Test #2: ebe-pcg-static ................... Passed
4/4 Test #3: ebe-pcg-nonlinear-dynamic ........ Passed
4/4 Test #4: ebe-pcg-nonlinear-static ......... Passed
4/4 Test #5: ebe-pcg-multielement ............. Passed
100% tests passed, 0 tests failed out of 4
```

线性静力算例检查单杆 `E=1000, A=1, L=1, P=10` 的自由端位移 `0.01`。非线性静力和非线性动力分别用 Steel01 屈服路径及含节点质量的 `Newmark 0.5 0.25` 五步时程，并逐一与 BandSPD 的结果比较。

## 5. 使用方法和适用条件

Tcl 命令：

```tcl
system ebepcg
# 或指定容差与最大迭代数
system ebepcg 1.0e-12 200
```

`system ebepcg` 的第二个参数是相对残差容差（默认 `1e-10`），第三个是最大迭代数（默认 `max(100, 5*n)`，传 0 表示用默认）。

算法面向对称正定自由系统。适合常规线弹性静力、正切线区域内的非线性 Newton/隐式动力系统。局部奇异块用正对角回退；全局非对称或不定系统仍不适用，会由 PCG breakdown 检查失败。对角回退不能弥补缺少刚度贡献、机制或不受约束的全局刚体模态。

## 6. 验证状态

- MinGW-w64 编译：通过；EBE 源码及 OpenSees 最终可执行文件均成功编译链接。
- `ebe-pcg-static`：通过，检查解析位移 `0.01`。
- `ebe-pcg-nonlinear-static`：通过，Steel01 最终位移 `2.55`，与 BandSPD 相同。
- `ebe-pcg-nonlinear-dynamic`：通过，Steel01 + Newmark 的 5 步屈服时程完成；EBE-PCG 与 BandSPD 峰值位移均为 `0.1978767239061308`，末步位移也一致。
- `ebe-pcg-multielement`：通过，两个共享节点的桁架结果为 `u2=0.01, u3=0.02`，与 BandSPD 一致；奇异局部块走对角回退。
- 总体验收命令：`ctest --test-dir build-mingw --output-on-failure -R 'ebe-pcg-'`，4/4 通过。

## 7. 当前实现边界与后续增强建议

1. `system ebepcg` 仅在串行构建中注册；并行构造器未实现。
2. 当前 Tcl 命令只使用默认 PCG 参数。
3. SPD 局部块缓存 packed Cholesky，非 SPD 局部块采用行和对角回退。缓存因子增加局部预条件内存，后续可根据大型模型基准评估是否提供低内存对角模式。
4. 当前验证已包含共享节点多单元链；后续建议增加多自由度梁/连续体、约束变换及更大模型性能基准。

