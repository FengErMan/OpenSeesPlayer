#include "EBECudaAccelerator.h"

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

// Plain C ABI exported by EBECudaKernels.cu (see ebe_cuda_* there).
typedef int (*EbeCudaCreateFn)(void **, int, int, const int *, const int *,
                               const int *, const int *, const double *,
                               const double *, const double *,
                               const int *, int, char *, int);
typedef int (*EbeCudaUpdateValuesFn)(void *, const double *, const double *,
                                     const double *, char *, int);
typedef int (*EbeCudaBeginSolveFn)(void *, const double *, int, char *, int);
typedef int (*EbeCudaPcgInitFn)(void *, double *, char *, int);
typedef int (*EbeCudaPcgStepFn)(void *, double, double *, double *, double *, char *, int);
typedef int (*EbeCudaTrueResidualFn)(void *, double *, char *, int);
typedef int (*EbeCudaGetSolutionFn)(void *, double *, int, char *, int);
typedef void (*EbeCudaDestroyFn)(void *);
typedef int (*EbeCudaDeviceNameFn)(char *, int);

namespace {

const char *const kLibraryName = 
#ifdef _WIN32
    "ebeCuda.dll";
#else
    "libebeCuda.so";
#endif

// Diagnostics are printed once per process: the accelerator is consulted on
// every PCG iteration, so repeating them would flood the log.
bool activeReported = false;
bool failureReported = false;

bool backendDisabledByEnv()
{
    const char *flag = std::getenv("OPENSEES_EBE_CUDA");
    if (flag == 0) return false;
    return flag[0] == '0' || flag[0] == 'o' || flag[0] == 'O' ||
           flag[0] == 'f' || flag[0] == 'F' || flag[0] == 'n' || flag[0] == 'N';
}

} // namespace

EBECudaAccelerator::EBECudaAccelerator()
    : lib(0), problem(0), nDof(0), nContrib(0), available(false),
      loadTried(false), uploaded(false), fnCreate(0), fnUpdateValues(0),
      fnBeginSolve(0),
      fnPcgInit(0), fnPcgStep(0), fnTrueResidual(0), fnGetSolution(0),
      fnDestroy(0), fnDeviceName(0)
{
}

EBECudaAccelerator::~EBECudaAccelerator()
{
    release();
    if (lib != 0) {
        libClose(reinterpret_cast<LibHandle>(lib));
        lib = 0;
    }
    available = false;
}

bool EBECudaAccelerator::ensureLoaded()
{
    if (available) return true;
    if (loadTried) return false;
    loadTried = true;

    if (backendDisabledByEnv()) {
        if (!failureReported) {
            opserr << "EBELinSOE: CUDA backend disabled by OPENSEES_EBE_CUDA - "
                      "using the CPU path" << endln;
            failureReported = true;
        }
        return false;
    }

    lib = reinterpret_cast<void *>(libOpen(kLibraryName));
    if (lib == 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: " << kLibraryName << " not found (" << libError()
                   << ") - using the CPU path" << endln;
            failureReported = true;
        }
        return false;
    }

    LibHandle handle = reinterpret_cast<LibHandle>(lib);
    fnCreate = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_create")));
    fnUpdateValues = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_update_values")));
    fnBeginSolve = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_begin_solve")));
    fnPcgInit = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_pcg_init")));
    fnPcgStep = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_pcg_step")));
    fnTrueResidual = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_true_residual")));
    fnGetSolution = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_get_solution")));
    fnDestroy = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_destroy")));
    fnDeviceName = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(libSymbol(handle, "ebe_cuda_device_name")));

    if (fnCreate == 0 || fnBeginSolve == 0 || fnPcgInit == 0 || fnPcgStep == 0 ||
        fnTrueResidual == 0 || fnGetSolution == 0 || fnDestroy == 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: " << kLibraryName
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

bool EBECudaAccelerator::upload(int nDofIn, int nContribIn, const int *slotOff,
                               const int *blkOff, const int *msz, const int *gidx,
                               const double *blk, const double *fact,
                               const double *diag,
                               const int *colorOf, int nColors)
{
    release();

    if (nDofIn <= 0 || nContribIn <= 0) return false;
    if (!ensureLoaded()) return false;

    char msg[256];
    msg[0] = '\0';
    void *devProblem = 0;
    EbeCudaCreateFn create = reinterpret_cast<EbeCudaCreateFn>(reinterpret_cast<uintptr_t>(fnCreate));
    int rc = create(&devProblem, nDofIn, nContribIn, slotOff, blkOff, msz, gidx,
                    blk, fact, diag, colorOf, nColors, msg,
                    static_cast<int>(sizeof(msg)));
    if (rc != 0 || devProblem == 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: cannot upload the EBE problem to the GPU (" << msg
                   << ") - using the CPU path" << endln;
            failureReported = true;
        }
        // A rejected upload (out of memory, no device) will not fix itself.
        available = false;
        return false;
    }

    problem = devProblem;
    nDof = nDofIn;
    nContrib = nContribIn;
    uploaded = true;

    if (!activeReported) {
        char device[160];
        device[0] = '\0';
        if (fnDeviceName != 0) {
            EbeCudaDeviceNameFn nameFn = reinterpret_cast<EbeCudaDeviceNameFn>(reinterpret_cast<uintptr_t>(fnDeviceName));
            if (nameFn(device, static_cast<int>(sizeof(device))) != 0)
                device[0] = '\0';
        }
        opserr << "EBELinSOE: CUDA PCG backend active on "
               << (device[0] != '\0' ? device : "CUDA device") << " ("
               << nContrib << " element blocks, " << nDof << " equations)" << endln;
        activeReported = true;
    }
    return true;
}

bool EBECudaAccelerator::updateValues(const double *blk, const double *fact,
                                      const double *diag)
{
    if (!available || problem == 0 || blk == 0 || fact == 0 || diag == 0)
        return false;
    if (fnUpdateValues == 0) return false;   // symbol absent (old DLL): caller falls back to upload()

    char msg[256];
    msg[0] = '\0';
    EbeCudaUpdateValuesFn fn = reinterpret_cast<EbeCudaUpdateValuesFn>(reinterpret_cast<uintptr_t>(fnUpdateValues));
    if (fn(problem, blk, fact, diag, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU updateValues failed (" << msg
                   << ") - falling back to a full upload" << endln;
            failureReported = true;
        }
        // Drop the (now stale) device problem so the caller can rebuild it via
        // upload(), but keep `available` true: the backend/library itself is
        // still loaded and usable. Setting available=false here would make the
        // caller's upload() fallback fail too (ensureLoaded sees available==false
        // && loadTried==true and bails), permanently disabling the GPU path for
        // what may be a transient runtime error.
        release();
        return false;
    }
    return true;
}

bool EBECudaAccelerator::beginSolve(const double *b, int nDofIn)
{
    if (!available || problem == 0 || b == 0) return false;
    if (nDofIn != nDof) return false;

    char msg[256];
    msg[0] = '\0';
    EbeCudaBeginSolveFn fn = reinterpret_cast<EbeCudaBeginSolveFn>(reinterpret_cast<uintptr_t>(fnBeginSolve));
    if (fn(problem, b, nDofIn, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU beginSolve failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool EBECudaAccelerator::pcgInit(double *rhoOut)
{
    if (!available || problem == 0 || rhoOut == 0) return false;

    char msg[256];
    msg[0] = '\0';
    EbeCudaPcgInitFn fn = reinterpret_cast<EbeCudaPcgInitFn>(reinterpret_cast<uintptr_t>(fnPcgInit));
    if (fn(problem, rhoOut, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU pcgInit failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool EBECudaAccelerator::pcgStep(double rho, double *denom, double *rnorm, double *rhoNew)
{
    if (!available || problem == 0 || denom == 0 || rnorm == 0 || rhoNew == 0)
        return false;

    char msg[256];
    msg[0] = '\0';
    EbeCudaPcgStepFn fn = reinterpret_cast<EbeCudaPcgStepFn>(reinterpret_cast<uintptr_t>(fnPcgStep));
    if (fn(problem, rho, denom, rnorm, rhoNew, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU pcgStep failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool EBECudaAccelerator::trueResidual(double *normOut)
{
    if (!available || problem == 0 || normOut == 0) return false;

    char msg[256];
    msg[0] = '\0';
    EbeCudaTrueResidualFn fn = reinterpret_cast<EbeCudaTrueResidualFn>(reinterpret_cast<uintptr_t>(fnTrueResidual));
    if (fn(problem, normOut, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU trueResidual failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

bool EBECudaAccelerator::getSolution(double *x, int nDofIn)
{
    if (!available || problem == 0 || x == 0) return false;
    if (nDofIn != nDof) return false;

    char msg[256];
    msg[0] = '\0';
    EbeCudaGetSolutionFn fn = reinterpret_cast<EbeCudaGetSolutionFn>(reinterpret_cast<uintptr_t>(fnGetSolution));
    if (fn(problem, x, nDofIn, msg, static_cast<int>(sizeof(msg))) != 0) {
        if (!failureReported) {
            opserr << "EBELinSOE: GPU getSolution failed (" << msg
                   << ") - falling back to the CPU path" << endln;
            failureReported = true;
        }
        release();
        available = false;
        return false;
    }
    return true;
}

void EBECudaAccelerator::release()
{
    if (problem != 0) {
        EbeCudaDestroyFn destroy = reinterpret_cast<EbeCudaDestroyFn>(reinterpret_cast<uintptr_t>(fnDestroy));
        if (destroy != 0) destroy(problem);
        problem = 0;
    }
    uploaded = false;
    nDof = 0;
    nContrib = 0;
}
