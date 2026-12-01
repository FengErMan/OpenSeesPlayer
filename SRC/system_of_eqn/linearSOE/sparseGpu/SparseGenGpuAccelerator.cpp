#include "SparseGenGpuAccelerator.h"

#include <OPS_Globals.h>

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
typedef HMODULE LibHandle;
typedef FARPROC LibSymbol;
static LibHandle libOpen(const char *name) { return ::LoadLibraryA(name); }
static LibSymbol libSymbol(LibHandle lib, const char *name)
{
    return ::GetProcAddress(lib, name);
}
static void libClose(LibHandle lib) { ::FreeLibrary(lib); }
static const char *libError()
{
    static char buf[96];
    std::snprintf(buf, sizeof(buf), "LoadLibrary error %lu",
                  static_cast<unsigned long>(::GetLastError()));
    return buf;
}
#else
#  include <dlfcn.h>
typedef void *LibHandle;
typedef void *LibSymbol;
static LibHandle libOpen(const char *name) { return ::dlopen(name, RTLD_NOW); }
static LibSymbol libSymbol(LibHandle lib, const char *name) { return ::dlsym(lib, name); }
static void libClose(LibHandle lib) { ::dlclose(lib); }
static const char *libError() { return ::dlerror(); }
#endif

// Plain C ABI exported by SparseGenGpuKernels.cu (see spgpu_cuda_* there).
typedef int (*SpGpuCudaCreateFn)(void **, int, int, const double *, const int *,
                                 const int *, const double *, char *, int);
typedef int (*SpGpuCudaUpdateValuesFn)(void *, const double *, const double *,
                                       char *, int);
typedef int (*SpGpuCudaBeginSolveFn)(void *, const double *, int, char *, int);
typedef int (*SpGpuCudaPcgInitFn)(void *, double *, char *, int);
typedef int (*SpGpuCudaPcgStepFn)(void *, double, double *, double *, double *, char *, int);
typedef int (*SpGpuCudaTrueResidualFn)(void *, double *, char *, int);
typedef int (*SpGpuCudaGetSolutionFn)(void *, double *, int, char *, int);
typedef void (*SpGpuCudaDestroyFn)(void *);
typedef int (*SpGpuCudaDeviceNameFn)(char *, int);

namespace {

const char *const kLibraryName =
#ifdef _WIN32
    "sparseGpuCuda.dll";
#else
    "libsparseGpuCuda.so";
#endif

// Diagnostics are printed once per process.
bool activeReported = false;
bool failureReported = false;

bool backendDisabledByEnv()
{
    const char *flag = std::getenv("OPENSEES_SPARSEGPU_CUDA");
    if (flag == 0) return false;
    return flag[0] == '0' || flag[0] == 'o' || flag[0] == 'O' ||
           flag[0] == 'f' || flag[0] == 'F' || flag[0] == 'n' || flag[0] == 'N';
}

} // namespace

SparseGenGpuAccelerator::SparseGenGpuAccelerator()
    : lib(0), problem(0), nDof(0), nnz(0), available(false), loadTried(false),
      uploaded(false), fnCreate(0), fnUpdateValues(0), fnBeginSolve(0),
      fnPcgInit(0), fnPcgStep(0), fnTrueResidual(0), fnGetSolution(0),
      fnDestroy(0), fnDeviceName(0)
{
}

SparseGenGpuAccelerator::~SparseGenGpuAccelerator()
{
    release();
    if (lib != 0) {
        libClose(reinterpret_cast<LibHandle>(lib));
        lib = 0;
    }
    available = false;
}

bool SparseGenGpuAccelerator::ensureLoaded()
{
    if (available) return true;
    if (loadTried) return false;
    loadTried = true;

    if (backendDisabledByEnv()) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: CUDA backend disabled by "
                      "OPENSEES_SPARSEGPU_CUDA - using the CPU path" << endln;
            failureReported = true;
        }
        return false;
    }

    lib = reinterpret_cast<void *>(libOpen(kLibraryName));
    if (lib == 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: " << kLibraryName << " not found ("
                   << libError() << ") - using the CPU path" << endln;
            failureReported = true;
        }
        return false;
    }

    LibHandle handle = reinterpret_cast<LibHandle>(lib);
    fnCreate = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_create")));
    fnUpdateValues = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_update_values")));
    fnBeginSolve = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_begin_solve")));
    fnPcgInit = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_pcg_init")));
    fnPcgStep = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_pcg_step")));
    fnTrueResidual = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_true_residual")));
    fnGetSolution = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_get_solution")));
    fnDestroy = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_destroy")));
    fnDeviceName = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "spgpu_cuda_device_name")));

    if (fnCreate == 0 || fnBeginSolve == 0 || fnPcgInit == 0 || fnPcgStep == 0 ||
        fnTrueResidual == 0 || fnGetSolution == 0 || fnDestroy == 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: " << kLibraryName
                   << " does not export the expected symbols - using the CPU path"
                   << endln;
            failureReported = true;
        }
        libClose(reinterpret_cast<LibHandle>(lib));
        lib = 0;
        return false;
    }

    available = true;
    return true;
}

bool SparseGenGpuAccelerator::upload(int nDofIn, int nnzIn, const double *val,
                                     const int *rowPtr, const int *colInd,
                                     const double *diag)
{
    release();

    if (nDofIn <= 0 || nnzIn <= 0) return false;
    if (!ensureLoaded()) return false;

    char msg[256];
    msg[0] = '\0';
    void *devProblem = 0;
    SpGpuCudaCreateFn create = reinterpret_cast<SpGpuCudaCreateFn>(reinterpret_cast<uintptr_t>(fnCreate));
    int rc = create(&devProblem, nDofIn, nnzIn, val, rowPtr, colInd, diag, msg,
                    static_cast<int>(sizeof(msg)));
    if (rc != 0 || devProblem == 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: cannot upload the sparse problem to "
                      "the GPU (" << msg << ") - using the CPU path" << endln;
            failureReported = true;
        }
        available = false;
        return false;
    }

    problem = devProblem;
    nDof = nDofIn;
    nnz = nnzIn;
    uploaded = true;

    if (!activeReported) {
        char device[160];
        device[0] = '\0';
        if (fnDeviceName != 0) {
            SpGpuCudaDeviceNameFn nameFn = reinterpret_cast<SpGpuCudaDeviceNameFn>(reinterpret_cast<uintptr_t>(fnDeviceName));
            if (nameFn(device, static_cast<int>(sizeof(device))) != 0)
                device[0] = '\0';
        }
        opserr << "SparseGenGpuLinSOE: CUDA PCG backend active on "
               << (device[0] != '\0' ? device : "CUDA device") << " ("
               << nnz << " non-zeros, " << nDof << " equations)" << endln;
        activeReported = true;
    }
    return true;
}

bool SparseGenGpuAccelerator::updateValues(const double *val, const double *diag)
{
    if (!available || problem == 0 || val == 0 || diag == 0) return false;
    if (fnUpdateValues == 0) return false;   // symbol absent (old DLL): caller falls back to upload()

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaUpdateValuesFn fn = reinterpret_cast<SpGpuCudaUpdateValuesFn>(reinterpret_cast<uintptr_t>(fnUpdateValues));
    if (fn(problem, val, diag, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU updateValues failed (" << msg
                   << ") - falling back to a full upload" << endln;
            failureReported = true;
        }
        // Drop the (now stale) device problem so the caller can rebuild it via
        // upload(), but keep `available` true so that upload() fallback still
        // works (see EBECudaAccelerator::updateValues for the full rationale).
        release();
        return false;
    }
    return true;
}

bool SparseGenGpuAccelerator::beginSolve(const double *b, int nDofIn)
{
    if (!available || problem == 0 || b == 0) return false;
    if (nDofIn != nDof) return false;

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaBeginSolveFn fn = reinterpret_cast<SpGpuCudaBeginSolveFn>(reinterpret_cast<uintptr_t>(fnBeginSolve));
    if (fn(problem, b, nDofIn, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU beginSolve failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool SparseGenGpuAccelerator::pcgInit(double *rhoOut)
{
    if (!available || problem == 0 || rhoOut == 0) return false;

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaPcgInitFn fn = reinterpret_cast<SpGpuCudaPcgInitFn>(reinterpret_cast<uintptr_t>(fnPcgInit));
    if (fn(problem, rhoOut, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU pcgInit failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool SparseGenGpuAccelerator::pcgStep(double rho, double *denom, double *rnorm, double *rhoNew)
{
    if (!available || problem == 0 || denom == 0 || rnorm == 0 || rhoNew == 0)
        return false;

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaPcgStepFn fn = reinterpret_cast<SpGpuCudaPcgStepFn>(reinterpret_cast<uintptr_t>(fnPcgStep));
    if (fn(problem, rho, denom, rnorm, rhoNew, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU pcgStep failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool SparseGenGpuAccelerator::trueResidual(double *normOut)
{
    if (!available || problem == 0 || normOut == 0) return false;

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaTrueResidualFn fn = reinterpret_cast<SpGpuCudaTrueResidualFn>(reinterpret_cast<uintptr_t>(fnTrueResidual));
    if (fn(problem, normOut, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU trueResidual failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool SparseGenGpuAccelerator::getSolution(double *x, int nDofIn)
{
    if (!available || problem == 0 || x == 0) return false;
    if (nDofIn != nDof) return false;

    char msg[256];
    msg[0] = '\0';
    SpGpuCudaGetSolutionFn fn = reinterpret_cast<SpGpuCudaGetSolutionFn>(reinterpret_cast<uintptr_t>(fnGetSolution));
    if (fn(problem, x, nDofIn, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "SparseGenGpuLinSOE: GPU getSolution failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

void SparseGenGpuAccelerator::release()
{
    if (problem != 0) {
        SpGpuCudaDestroyFn destroy = reinterpret_cast<SpGpuCudaDestroyFn>(reinterpret_cast<uintptr_t>(fnDestroy));
        if (destroy != 0) destroy(problem);
        problem = 0;
    }
    uploaded = false;
    nDof = 0;
    nnz = 0;
}
