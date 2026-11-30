/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
** ****************************************************************** */
//
// CudaErrorCheck.h - shared CUDA / cuBLAS / cuSPARSE error-checking helpers.
//
// Both GPU backends (ebe/cuda/EBECudaKernels.cu and
// sparseGpu/cuda/SparseGenGpuKernels.cu) are compiled by nvcc into standalone
// DLLs and loaded at run time, so they can only report failures through the
// plain-C "char *msg, int msgLen" convention. Before this header they each
// hand-wrote the same "check status, write msg, return code" boilerplate in
// every exported function.
//
// This header centralises that logic into three macros plus two message
// writers. A backend includes it with a relative path (both .cu files live two
// levels below linearSOE/, so: #include "../../CudaErrorCheck.h").
//
// Every macro takes an explicit `ret` argument (the error code to return) so
// each call site keeps its original, meaningful return value; the macros only
// eliminate the repeated status-check + message + return ceremony.
//
// The `_GOTO` variants jump to a caller label instead of returning, for the
// create() functions that must release partially-allocated resources. A caller
// using a _GOTO macro must declare `int _cec_ret = 0;` before the label and
// `return _cec_ret;` after it (see EBECudaKernels.cu / SparseGenGpuKernels.cu).
//
// Usage:
//   CUDA_CHECK(cudaMemcpy(...), 3, msg, msgLen);
//   KERNEL_CHECK("someKernel", 4, msg, msgLen);
//   CUBLAS_CHECK(cublasDdot(...), 3, msg, msgLen);
//   CUSPARSE_CHECK(cusparseSpMV(...), 3, msg, msgLen);
//
// The CHECK macros assume they are used inside a function that returns int and
// that `msg` / `msgLen` are in scope. They also require this header's helper
// setCudaMessage / setBlasMessage / setSparseMessage (defined below).

#ifndef CUDA_ERROR_CHECK_H
#define CUDA_ERROR_CHECK_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

// ---------------------------------------------------------------------------
// Message writers
// ---------------------------------------------------------------------------

inline void cecSetMessage(char *msg, int msgLen, const char *text)
{
    if (msg != 0 && msgLen > 0) {
        std::strncpy(msg, text, static_cast<size_t>(msgLen) - 1);
        msg[msgLen - 1] = '\0';
    }
}

inline void cecSetCudaMessage(char *msg, int msgLen, const char *where,
                              cudaError_t err)
{
    if (msg != 0 && msgLen > 0) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "%s: %s", where,
                      cudaGetErrorString(err));
    }
}

inline void cecSetBlasMessage(char *msg, int msgLen, const char *where,
                              int status)
{
    if (msg != 0 && msgLen > 0) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "%s: cuBLAS status %d",
                      where, status);
    }
}

inline void cecSetSparseMessage(char *msg, int msgLen, const char *where,
                                int status)
{
    if (msg != 0 && msgLen > 0) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "%s: cuSPARSE status %d",
                      where, status);
    }
}

// ---------------------------------------------------------------------------
// Check macros (each returns `ret` on failure after writing `msg`)
// ---------------------------------------------------------------------------

// Evaluate a cudaError_t-returning expression; on failure write the message and
// return `ret`.
#define CUDA_CHECK(expr, where, ret, msg, msgLen)                              \
    do {                                                                       \
        cudaError_t _cec_err = (expr);                                         \
        if (_cec_err != cudaSuccess) {                                         \
            cecSetCudaMessage((msg), (msgLen), (where), _cec_err);             \
            return (ret);                                                      \
        }                                                                      \
    } while (0)

// Check the last kernel-launch error (call right after a <<<...>>> launch).
#define KERNEL_CHECK(where, ret, msg, msgLen)                                  \
    CUDA_CHECK(cudaGetLastError(), (where), (ret), (msg), (msgLen))

// Evaluate a cublasStatus_t-returning expression; on failure write the message
// and return `ret`. Both cuBLAS and cuSPARSE use 0 for "success", so a plain
// integer compare keeps this header free of any cuBLAS/cuSPARSE include.
#define CUBLAS_CHECK(expr, where, ret, msg, msgLen)                            \
    do {                                                                       \
        int _cec_bl = static_cast<int>((expr));                                \
        if (_cec_bl != 0) {                                                    \
            cecSetBlasMessage((msg), (msgLen), (where), _cec_bl);              \
            return (ret);                                                      \
        }                                                                      \
    } while (0)

// Evaluate a cusparseStatus_t-returning expression; on failure write the
// message and return `ret`. (Same 0-means-success convention as cuBLAS.)
#define CUSPARSE_CHECK(expr, where, ret, msg, msgLen)                          \
    do {                                                                       \
        int _cec_sp = static_cast<int>((expr));                                \
        if (_cec_sp != 0) {                                                    \
            cecSetSparseMessage((msg), (msgLen), (where), _cec_sp);            \
            return (ret);                                                      \
        }                                                                      \
    } while (0)

// Variant of CUDA_CHECK that jumps to a caller-provided label (e.g. `fail:`
// where partially-allocated resources are released) instead of returning.
// Used by the create() functions, which must free what they allocated so far.
#define CUDA_CHECK_GOTO(expr, where, ret, msg, msgLen, label)                  \
    do {                                                                       \
        cudaError_t _cec_ge = (expr);                                          \
        if (_cec_ge != cudaSuccess) {                                          \
            cecSetCudaMessage((msg), (msgLen), (where), _cec_ge);              \
            _cec_ret = (ret);                                                  \
            goto label;                                                        \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK_GOTO(expr, where, ret, msg, msgLen, label)                \
    do {                                                                       \
        int _cec_gb = static_cast<int>((expr));                                \
        if (_cec_gb != 0) {                                                    \
            cecSetBlasMessage((msg), (msgLen), (where), _cec_gb);              \
            _cec_ret = (ret);                                                  \
            goto label;                                                        \
        }                                                                      \
    } while (0)

#define CUSPARSE_CHECK_GOTO(expr, where, ret, msg, msgLen, label)              \
    do {                                                                       \
        int _cec_gs = static_cast<int>((expr));                                \
        if (_cec_gs != 0) {                                                    \
            cecSetSparseMessage((msg), (msgLen), (where), _cec_gs);            \
            _cec_ret = (ret);                                                  \
            goto label;                                                        \
        }                                                                      \
    } while (0)

#endif // CUDA_ERROR_CHECK_H
