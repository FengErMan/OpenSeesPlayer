# OpenSees Source Code Repository [![CMake Build](https://github.com/OpenSees/OpenSees/actions/workflows/build_cmake.yml/badge.svg)](https://github.com/OpenSees/OpenSees/actions/workflows/build_cmake.yml)

This git repository contains all revisions to OpenSees source code since Version 2.3.2.

Older revisions of the code are available upon request.

If you plan on collaborating or even using OpenSees as your base code it is highly recommended that
you FORK this repo to your own account and work on it there. We will not allow anybody to write to
this repo. Only PULL requests will be considered. To fork the repo click on the FORK at the top of this page.

For a brief outline on forking we suggest:
https://www.atlassian.com/git/tutorials/comparing-workflows/forking-workflow

For a brief introduction to using your new FORK we suggest:
https://www.atlassian.com/git/tutorials/saving-changes

## Documentation
The documentation for OpenSees is being moved to a parellel github repo:
https://github.com/OpenSees/OpenSeesDocumentation

The documentation (in its present form) can be viewed in the browser using the following url:
https://OpenSees.github.io/OpenSeesDocumentation

## Build Instructions
Steps to build OpenSees on Windows, Linux, and Mac:
https://opensees.github.io/OpenSeesDocumentation/developer/build.html

### 本仓库（MSYS2 MinGW-w64 + CUDA）编译命令

本仓库采用 **MSYS2 MinGW-w64 编译主程序 + nvcc 编译 CUDA 后端** 的混合方案：

- 主程序 `OpenSees.exe` 由 MSYS2 的 `g++`/`gfortran` 编译（MinGW 无法承载 nvcc）。
- 两个 CUDA 后端 `ebeCuda.dll`（EBE-PCG）与 `sparseGpuCuda.dll`（稀疏 CSR PCG）
  由 `nvcc` 编译，借助 MSVC 14.29 + Win10 SDK 完成 host 编译，运行期由求解器
  通过纯 C ABI 动态加载，缺失或 GPU 不可用时静默回退 CPU。

编译命令在 **Windows PowerShell** 中执行（不要用 MSYS2 bash 的 `export` 语法）：

```powershell
# 1. 进入源码目录，并把 MinGW 工具链加入 PATH（每次开新窗口都要做）
Set-Location 'D:\feng\workspace\OpenSeesPlayer'
$env:Path = "C:\msys64\mingw64\bin;" + $env:Path

# 2. 首次构建先配置（build-mingw 已存在则跳过此步）
cmake -S . -B build-mingw -G 'MinGW Makefiles' `
  -DCMAKE_C_COMPILER='C:/msys64/mingw64/bin/gcc.exe' `
  -DCMAKE_CXX_COMPILER='C:/msys64/mingw64/bin/g++.exe' `
  -DCMAKE_Fortran_COMPILER='C:/msys64/mingw64/bin/gfortran.exe' `
  -DCMAKE_BUILD_TYPE=Release `
  -DOPS_FINAL_TARGET=OpenSees `
  -DCMAKE_PREFIX_PATH='C:/msys64/mingw64' `
  -DTCL_INCLUDE_DIR='C:/msys64/mingw64/include' `
  -DTCL_LIBRARY='C:/msys64/mingw64/lib/libtcl86.dll.a' `
  -DHDF5_ROOT='C:/msys64/mingw64' `
  -DEigen3_INCLUDE_DIR='C:/msys64/mingw64/include/eigen3'

# 3. 编译（会自动连带编译 CUDA 后端 DLL 和主程序）
cmake --build build-mingw --target OpenSees --parallel 8
```

增量编译（日常改完 `.cu` / `.cpp` 后）只需重新执行第 1 步和第 3 步：

```powershell
Set-Location 'D:\feng\workspace\OpenSeesPlayer'
$env:Path = "C:\msys64\mingw64\bin;" + $env:Path
cmake --build build-mingw --target OpenSees --parallel 8
```

只重编 CUDA 后端（不碰主程序，最快验证 `.cu` 改动）：

```powershell
Set-Location 'D:\feng\workspace\OpenSeesPlayer'
$env:Path = "C:\msys64\mingw64\bin;" + $env:Path

cmake --build build-mingw --target ebeCudaBackend        # 只重编 EBE-PCG 后端
cmake --build build-mingw --target sparseGpuCudaBackend  # 只重编稀疏矩阵后端
```

CUDA 相关配置（nvcc 路径 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8`、
`-arch=sm_86`、MSVC + Win10 SDK 探测）已在顶层 `CMakeLists.txt` 中写好并自动探测，
无需手动传参。更完整的从零编译说明见 `OpenSees-MinGW64-从零编译指南.md`。

## Modeling Questions
Issues related to modeling questions will be closed. Instead, post your modeling questions on the OpenSees 
message board or in the OpenSees Facebook group.
+ https://opensees.berkeley.edu/community
+ https://facebook.com/groups/opensees
