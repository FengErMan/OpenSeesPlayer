/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
** ****************************************************************** */
//
// SparseGenGpuKernels.cu - CUDA backend for a sparse (CSR) PCG solver.
//
// Unlike the element-by-element backend (EBECudaKernels.cu), this backend
// solves the explicitly-assembled sparse system A x = b stored in row-compacted
// (CSR) form. The matrix-vector product uses cuSPARSE, while the vector
// primitives (axpy / dot / norm / copy) are hand-written kernels that fuse the
// three per-step dot products into a single reduction, so the whole PCG
// iteration is resident on the device. Only the reduction scalars cross the
// PCIe bus once per iteration, plus the RHS once per solve and the solution
// once at the end.
//
// Build notes
// -----------
// This file is compiled by nvcc into a standalone DLL (sparseGpuCuda.dll) and
// loaded at run time by SparseGenGpuAccelerator.cpp. The OpenSees executable
// itself is built with MinGW, which cannot host nvcc, so the CUDA code and the
// solver communicate exclusively through the plain C ABI declared below. The
// DLL statically links the CUDA runtime, cuSPARSE and cuBLAS so it depends on
// nothing but the NVIDIA driver.

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cstdio>
#include <cstring>
#include <cmath>

#include "../../CudaErrorCheck.h"

namespace {

const int kThreadsPerBlock = 256;
const int kReductionBlocks = 256;   // max blocks for the dot-product reduction
const int kMaxDots = 4;             // max simultaneous dots in one reduction

struct SpGpuProblem {
    int nDof;
    int nnz;

    // CSR matrix (device resident).
    double *dVal;      // nnz
    int *dRowPtr;      // nDof + 1
    int *dColInd;      // nnz

    // Preconditioner diagonal (assembled 1/diag), length nDof.
    double *dDiag;

    // Resident PCG vectors, length nDof each.
    double *dX;   // solution increment
    double *dR;   // residual
    double *dZ;   // preconditioned residual
    double *dP;   // search direction
    double *dQ;   // A p
    double *dB;   // right-hand side

    // Scratch for the reductions. The device buffer holds one partial per
    // block per dot (3 dots in flight during a PCG step), laid out as
    // [kReductionBlocks * kMaxDots]. The pinned host buffer mirrors it for the
    // final host-side sum.
    double *dReduction;       // device partials: kReductionBlocks * kMaxDots
    double *dReductionHost;   // pinned host copy of the same layout

    // Library handles.
    cusparseHandle_t spHandle;
    cusparseDnVecDescr_t dnP;   // dense vector descriptor for the input (n)
    cusparseDnVecDescr_t dnQ;   // dense vector descriptor for the output (n)
    cusparseSpMatDescr_t matA;  // CSR descriptor for A (built once at create)
    void *dSpmvBuffer;          // persistent cuSPARSE SpMV workspace
    size_t spmvBufferSize;
};

void setMessage(char *msg, int msgLen, const char *text)
{
    cecSetMessage(msg, msgLen, text);
}

void setCudaMessage(char *msg, int msgLen, const char *where, cudaError_t err)
{
    cecSetCudaMessage(msg, msgLen, where, err);
}

// Diagonal Jacobi preconditioner: diag stores 1/A_ii, so z = diag * r.
__global__ void diagPrecondKernel(const double *__restrict__ diag,
                                  const double *__restrict__ r,
                                  double *__restrict__ z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = diag[i] * r[i];
    }
}

// y = a * x + b * y   (fused axpy, replaces cublasDaxpy)
__global__ void axpyKernel(double a, const double *__restrict__ x, double b,
                           double *__restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b * y[i];
}

// y = a * y   (in-place scale, replaces cublasDscal)
__global__ void scalKernel(double a, double *__restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * y[i];
}

// y = x   (device-to-device copy via kernel, avoids cudaMemcpy D2D round-trips)
__global__ void copyKernel(const double *__restrict__ x,
                           double *__restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

// Block-parallel multi-dot: computes up to kMaxDots independent dot products in
// a single launch. Each block reduces its slice of every dot into the shared
// `partials` buffer, laid out as [dot * kReductionBlocks + blockIdx.x], so a
// single cudaMemcpy brings all the dots' partials back at once.
//
// The input vectors are passed as up to kMaxDots explicit pointer pairs (x0/y0
// .. x3/y3) rather than a host array of device pointers, so the kernel reads
// only device-resident data and no host-side pointer array needs staging.
__global__ void multiDotKernel(const double *__restrict__ x0,
                               const double *__restrict__ y0,
                               const double *__restrict__ x1,
                               const double *__restrict__ y1,
                               const double *__restrict__ x2,
                               const double *__restrict__ y2,
                               const double *__restrict__ x3,
                               const double *__restrict__ y3,
                               int nDots, int n,
                               double *__restrict__ partials,
                               int partialStride)
{
    extern __shared__ double smem[];   // nDots * blockDim.x
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    const double *x[4] = { x0, x1, x2, x3 };
    const double *y[4] = { y0, y1, y2, y3 };

    // Per-dot running sum in registers.
    double sum[4];
    for (int d = 0; d < nDots; ++d) sum[d] = 0.0;

    for (; i < n; i += gridDim.x * blockDim.x) {
        for (int d = 0; d < nDots; ++d)
            sum[d] += x[d][i] * y[d][i];
    }

    for (int d = 0; d < nDots; ++d)
        smem[d * blockDim.x + tid] = sum[d];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int d = 0; d < nDots; ++d)
                smem[d * blockDim.x + tid] += smem[d * blockDim.x + tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int d = 0; d < nDots; ++d)
            partials[d * partialStride + blockIdx.x] = smem[d * blockDim.x];
    }
}

inline int gridFor(int n, int threads) {
    return (n + threads - 1) / threads;
}

inline int reductionGrid(int n, int threads) {
    int blocks = gridFor(n, threads);
    if (blocks > kReductionBlocks) blocks = kReductionBlocks;
    if (blocks < 1) blocks = 1;
    return blocks;
}

// Launch a single fused multi-dot, copy the partials back to the pinned host
// buffer, and finish the host-side sum into `out` (nDots entries). Returns 0 on
// success. The vectors are passed as up to kMaxDots explicit pointer pairs; any
// unused trailing pointer may be null (it is ignored).
static int launchMultiDot(SpGpuProblem *prob,
                          const double *x0, const double *y0,
                          const double *x1, const double *y1,
                          const double *x2, const double *y2,
                          const double *x3, const double *y3,
                          int nDots, double *out, char *msg, int msgLen)
{
    const int n = prob->nDof;
    const int blocks = reductionGrid(n, kThreadsPerBlock);
    const int stride = kReductionBlocks;

    multiDotKernel<<<blocks, kThreadsPerBlock,
                     kThreadsPerBlock * nDots * sizeof(double)>>>(
        x0, y0, x1, y1, x2, y2, x3, y3, nDots, n, prob->dReduction, stride);
    KERNEL_CHECK("multiDotKernel", 4, msg, msgLen);

    // Copy back all nDots partials in one transfer.
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(nDots) * blocks * sizeof(double),
                          cudaMemcpyDeviceToHost),
               "reduction copyback", 4, msg, msgLen);

    for (int d = 0; d < nDots; ++d) {
        double total = 0.0;
        const double *h = prob->dReductionHost + d * stride;
        for (int b = 0; b < blocks; ++b)
            total += h[b];
        out[d] = total;
    }
    return 0;
}

void releaseProblem(SpGpuProblem *prob)
{
    if (prob == 0) return;
    if (prob->dSpmvBuffer) cudaFree(prob->dSpmvBuffer);
    if (prob->matA) cusparseDestroySpMat(prob->matA);
    if (prob->dnP) cusparseDestroyDnVec(prob->dnP);
    if (prob->dnQ) cusparseDestroyDnVec(prob->dnQ);
    if (prob->spHandle) cusparseDestroy(prob->spHandle);
    if (prob->dVal) cudaFree(prob->dVal);
    if (prob->dRowPtr) cudaFree(prob->dRowPtr);
    if (prob->dColInd) cudaFree(prob->dColInd);
    if (prob->dDiag) cudaFree(prob->dDiag);
    if (prob->dX) cudaFree(prob->dX);
    if (prob->dR) cudaFree(prob->dR);
    if (prob->dZ) cudaFree(prob->dZ);
    if (prob->dP) cudaFree(prob->dP);
    if (prob->dQ) cudaFree(prob->dQ);
    if (prob->dB) cudaFree(prob->dB);
    if (prob->dReduction) cudaFree(prob->dReduction);
    if (prob->dReductionHost) cudaFreeHost(prob->dReductionHost);
    delete prob;
}

} // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

// Upload the assembled CSR matrix plus the preconditioner diagonal. The CSR
// arrays use 0-based indexing (rowPtr[i] .. rowPtr[i+1]-1 are the columns of
// row i). `diag` holds the assembled inverse diagonal 1/A_ii (length nDof).
__declspec(dllexport) int spgpu_cuda_create(void **out, int nDof, int nnz,
                                            const double *val, const int *rowPtr,
                                            const int *colInd, const double *diag,
                                            char *msg, int msgLen)
{
    if (out == 0) return 1;
    *out = 0;
    if (nDof <= 0 || nnz <= 0 || val == 0 || rowPtr == 0 || colInd == 0 ||
        diag == 0) {
        setMessage(msg, msgLen, "invalid problem description");
        return 2;
    }

    CUDA_CHECK(cudaSetDevice(0), "cudaSetDevice", 3, msg, msgLen);

    int _cec_ret = 0;

    SpGpuProblem *prob = new SpGpuProblem();
    prob->nDof = nDof;
    prob->nnz = nnz;
    prob->dVal = 0;
    prob->dRowPtr = 0;
    prob->dColInd = 0;
    prob->dDiag = 0;
    prob->dX = prob->dR = prob->dZ = prob->dP = prob->dQ = prob->dB = 0;
    prob->dReduction = 0;
    prob->dReductionHost = 0;
    prob->spHandle = 0;
    prob->dnP = 0;
    prob->dnQ = 0;
    prob->matA = 0;
    prob->dSpmvBuffer = 0;
    prob->spmvBufferSize = 0;

    struct { void **ptr; size_t bytes; const void *src; const char *name; } copies[] = {
        {(void **)&prob->dVal, static_cast<size_t>(nnz) * sizeof(double), val, "val"},
        {(void **)&prob->dRowPtr, static_cast<size_t>(nDof + 1) * sizeof(int), rowPtr, "rowPtr"},
        {(void **)&prob->dColInd, static_cast<size_t>(nnz) * sizeof(int), colInd, "colInd"},
        {(void **)&prob->dDiag, static_cast<size_t>(nDof) * sizeof(double), diag, "diag"},
    };
    for (size_t k = 0; k < sizeof(copies) / sizeof(copies[0]); ++k) {
        if (copies[k].bytes == 0) continue;
        CUDA_CHECK_GOTO(cudaMalloc(copies[k].ptr, copies[k].bytes), copies[k].name, 4, msg, msgLen, fail);
        CUDA_CHECK_GOTO(cudaMemcpy(*copies[k].ptr, copies[k].src, copies[k].bytes, cudaMemcpyHostToDevice),
                        copies[k].name, 4, msg, msgLen, fail);
    }

    // Resident vectors + reduction scratch.
    double **vecs[] = { &prob->dX, &prob->dR, &prob->dZ, &prob->dP, &prob->dQ, &prob->dB };
    for (size_t k = 0; k < sizeof(vecs) / sizeof(vecs[0]); ++k) {
        CUDA_CHECK_GOTO(cudaMalloc((void **)vecs[k], static_cast<size_t>(nDof) * sizeof(double)),
                        "vector buffers", 4, msg, msgLen, fail);
    }
    CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dReduction,
                               static_cast<size_t>(kReductionBlocks) * kMaxDots * sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);
    CUDA_CHECK_GOTO(cudaMallocHost((void **)&prob->dReductionHost,
                                   static_cast<size_t>(kReductionBlocks) * kMaxDots * sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);

    // cuSPARSE handle.
    CUSPARSE_CHECK_GOTO(cusparseCreate(&prob->spHandle), "cusparseCreate", 5, msg, msgLen, fail);

    // Dense vector descriptors for the SpMV: input (p) and output (q). The
    // value pointers are fixed to the resident dP/dQ buffers, which the SpMV
    // always operates on.
    CUSPARSE_CHECK_GOTO(cusparseCreateDnVec(&prob->dnP, nDof, prob->dP, CUDA_R_64F),
                        "cusparseCreateDnVec(p)", 7, msg, msgLen, fail);
    CUSPARSE_CHECK_GOTO(cusparseCreateDnVec(&prob->dnQ, nDof, prob->dQ, CUDA_R_64F),
                        "cusparseCreateDnVec(q)", 7, msg, msgLen, fail);

    // CSR descriptor for A, 0-based, built once.
    CUSPARSE_CHECK_GOTO(cusparseCreateCsr(&prob->matA, nDof, nDof, nnz,
                                          prob->dRowPtr, prob->dColInd, prob->dVal,
                                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                          CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
                        "cusparseCreateCsr", 7, msg, msgLen, fail);

    // Size and allocate the persistent SpMV workspace.
    {
        const double alpha = 1.0, beta = 0.0;
        CUSPARSE_CHECK_GOTO(cusparseSpMV_bufferSize(prob->spHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                    &alpha, prob->matA, prob->dnP, &beta, prob->dnQ,
                                                    CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                                    &prob->spmvBufferSize),
                            "cusparseSpMV_bufferSize", 7, msg, msgLen, fail);
        if (prob->spmvBufferSize > 0) {
            CUDA_CHECK_GOTO(cudaMalloc(&prob->dSpmvBuffer, prob->spmvBufferSize),
                            "spmv buffer", 4, msg, msgLen, fail);
        }
    }

    *out = prob;
    return 0;

fail:
    releaseProblem(prob);
    return _cec_ret;
}

__declspec(dllexport) void spgpu_cuda_destroy(void *handle)
{
    releaseProblem(static_cast<SpGpuProblem *>(handle));
}

// Update only the values that change on a tangent re-assembly with unchanged
// topology: the CSR values (dVal) and the preconditioner diagonal (dDiag). The
// row/col structure (dRowPtr/dColInd) is unchanged, so the device buffers and
// the cuSPARSE descriptors are reused; only these two arrays are copied. The
// caller must have created the problem with the same nDof/nnz/rowPtr/colInd.
__declspec(dllexport) int spgpu_cuda_update_values(void *handle,
                                                   const double *val,
                                                   const double *diag,
                                                   char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (val == 0 || diag == 0) { setMessage(msg, msgLen, "null update arrays"); return 2; }

    CUDA_CHECK(cudaMemcpy(prob->dVal, val,
                          static_cast<size_t>(prob->nnz) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "update val", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dDiag, diag,
                          static_cast<size_t>(prob->nDof) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "update diag", 3, msg, msgLen);
    return 0;
}

__declspec(dllexport) int spgpu_cuda_device_name(char *buf, int bufLen)
{
    if (buf == 0 || bufLen <= 0) return -1;
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return -1;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return -1;
    std::snprintf(buf, static_cast<size_t>(bufLen), "%s (sm_%d%d)", prop.name,
                  prop.major, prop.minor);
    return 0;
}

// ---------------------------------------------------------------------------
// Solve driver
// ---------------------------------------------------------------------------

// Copy the right-hand side b into the resident buffer and zero the solution.
__declspec(dllexport) int spgpu_cuda_begin_solve(void *handle, const double *b,
                                                 int nDof, char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (b == 0 || nDof != prob->nDof) { setMessage(msg, msgLen, "size mismatch"); return 2; }

    CUDA_CHECK(cudaMemcpy(prob->dB, b, static_cast<size_t>(nDof) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "upload b", 3, msg, msgLen);

    CUDA_CHECK(cudaMemset(prob->dX, 0, static_cast<size_t>(nDof) * sizeof(double)),
               "zero x", 4, msg, msgLen);
    return 0;
}

__declspec(dllexport) int spgpu_cuda_get_solution(void *handle, double *x, int nDof,
                                                  char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (x == 0 || nDof != prob->nDof) { setMessage(msg, msgLen, "size mismatch"); return 2; }

    CUDA_CHECK(cudaMemcpy(x, prob->dX, static_cast<size_t>(nDof) * sizeof(double),
                          cudaMemcpyDeviceToHost),
               "download x", 3, msg, msgLen);
    return 0;
}

// q = A p (CSR SpMV through cuSPARSE). Both p and q are the resident device
// vectors dP and dQ; the dense descriptors dnP/dnQ are already bound to them.
static int spmv(SpGpuProblem *prob, char *msg, int msgLen)
{
    const double alpha = 1.0, beta = 0.0;
    CUSPARSE_CHECK(cusparseSpMV(prob->spHandle,
                                CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, prob->matA, prob->dnP, &beta, prob->dnQ,
                                CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                prob->dSpmvBuffer),
                   "cusparseSpMV", -1, msg, msgLen);
    return 0;
}

// One PCG iteration (mirrors ebe_cuda_pcg_step, but SpMV via cuSPARSE and the
// dot/norm/axpy via cuBLAS). Returns 0 on success and fills the scalars.
__declspec(dllexport) int spgpu_cuda_pcg_step(void *handle, double rho,
                                              double *denomOut, double *rnormOut,
                                              double *rhoNewOut,
                                              char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (denomOut == 0 || rnormOut == 0 || rhoNewOut == 0) {
        setMessage(msg, msgLen, "null scalar output"); return 2;
    }

    const int n = prob->nDof;

    // q = A p  (through cuSPARSE)
    if (spmv(prob, msg, msgLen) != 0) return 3;

    // denom = p . q  (single fused multi-dot; only one PCIe copy-back)
    double dots[1];
    if (launchMultiDot(prob, prob->dP, prob->dQ,
                       0, 0, 0, 0, 0, 0, 1, dots, msg, msgLen) != 0) return 4;
    const double denom = dots[0];
    *denomOut = denom;

    const double alpha = rho / denom;

    // x += alpha p ; r -= alpha q  (fused axpy, replaces two cublasDaxpy)
    axpyKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        alpha, prob->dP, 1.0, prob->dX, n);
    KERNEL_CHECK("axpyKernel x", 4, msg, msgLen);
    axpyKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        -alpha, prob->dQ, 1.0, prob->dR, n);
    KERNEL_CHECK("axpyKernel r", 4, msg, msgLen);

    // z = M^-1 r
    diagPrecondKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dDiag, prob->dR, prob->dZ, n);
    KERNEL_CHECK("diagPrecondKernel", 4, msg, msgLen);

    // rnrm = ||r|| and rhoNew = r . z in ONE fused multi-dot (2 dots, 1 copy).
    double dots2[2];
    if (launchMultiDot(prob, prob->dR, prob->dR,
                       prob->dR, prob->dZ, 0, 0, 0, 0, 2, dots2, msg, msgLen) != 0)
        return 4;
    *rnormOut = std::sqrt(dots2[0]);
    *rhoNewOut = dots2[1];

    // p = z + beta p  (fused scal + axpy, replaces cublasDscal + cublasDaxpy)
    const double beta = *rhoNewOut / rho;
    scalKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(beta, prob->dP, n);
    KERNEL_CHECK("scalKernel p", 4, msg, msgLen);
    axpyKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        1.0, prob->dZ, 1.0, prob->dP, n);
    KERNEL_CHECK("axpyKernel p", 4, msg, msgLen);

    CUDA_CHECK(cudaDeviceSynchronize(), "pcg step sync", 4, msg, msgLen);
    return 0;
}

// Initialize the iteration: r = b, z = M^-1 r, rho = r . z, p = z.
__declspec(dllexport) int spgpu_cuda_pcg_init(void *handle, double *rhoOut,
                                              char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (rhoOut == 0) { setMessage(msg, msgLen, "null scalar output"); return 2; }

    const int n = prob->nDof;

    // r = b
    CUDA_CHECK(cudaMemcpy(prob->dR, prob->dB, static_cast<size_t>(n) * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "copy b to r", 3, msg, msgLen);

    // z = M^-1 r
    diagPrecondKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dDiag, prob->dR, prob->dZ, n);
    KERNEL_CHECK("diagPrecondKernel", 4, msg, msgLen);

    // rho = r . z  (fused multi-dot)
    double dots[1];
    if (launchMultiDot(prob, prob->dR, prob->dZ,
                       0, 0, 0, 0, 0, 0, 1, dots, msg, msgLen) != 0) return 4;
    *rhoOut = dots[0];

    // p = z  (device copy via kernel)
    copyKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dZ, prob->dP, n);
    KERNEL_CHECK("copyKernel p", 4, msg, msgLen);

    CUDA_CHECK(cudaDeviceSynchronize(), "pcg init sync", 4, msg, msgLen);
    return 0;
}

// Compute the true residual q = b - A x, then its 2-norm.
__declspec(dllexport) int spgpu_cuda_true_residual(void *handle, double *normOut,
                                                   char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (normOut == 0) { setMessage(msg, msgLen, "null scalar output"); return 2; }

    const int n = prob->nDof;

    // q = A x : the SpMV input descriptor dnP is bound to dP, so copy the
    // solution x into dP first, then multiply into dQ.
    CUDA_CHECK(cudaMemcpy(prob->dP, prob->dX, static_cast<size_t>(n) * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "copy x to p", 3, msg, msgLen);
    if (spmv(prob, msg, msgLen) != 0) return 3;

    // q = b - A x  (fused scal + axpy, replaces cublasDscal + cublasDaxpy)
    scalKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(-1.0, prob->dQ, n);
    KERNEL_CHECK("scalKernel true residual", 4, msg, msgLen);
    axpyKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        1.0, prob->dB, 1.0, prob->dQ, n);
    KERNEL_CHECK("axpyKernel true residual", 4, msg, msgLen);

    // ||q||  (sqrt(q . q) via fused multi-dot)
    double dots[1];
    if (launchMultiDot(prob, prob->dQ, prob->dQ,
                       0, 0, 0, 0, 0, 0, 1, dots, msg, msgLen) != 0) return 4;
    *normOut = std::sqrt(dots[0]);

    CUDA_CHECK(cudaDeviceSynchronize(), "true residual sync", 4, msg, msgLen);
    return 0;
}

} // extern "C"
