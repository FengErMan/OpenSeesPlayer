/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
** ****************************************************************** */
//
// SparseGenGpuKernels.cu - CUDA backend for a sparse (CSR) PCG solver.
//
// Unlike the element-by-element backend (EBECudaKernels.cu), this backend
// solves the explicitly-assembled sparse system A x = b stored in row-compacted
// (CSR) form. The matrix-vector product uses cuSPARSE, and the vector
// primitives (axpy / dot / norm / copy) use cuBLAS, so the whole PCG iteration
// is resident on the device. Only the reduction scalars cross the PCIe bus
// once per iteration, plus the RHS once per solve and the solution once at the
// end.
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
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <cmath>

#include "../../CudaErrorCheck.h"

namespace {

const int kThreadsPerBlock = 256;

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

    // Scratch for the single-scalar reductions.
    double *dReduction;
    double *dReductionHost;   // pinned host copy for the final reduction

    // Library handles.
    cusparseHandle_t spHandle;
    cublasHandle_t blasHandle;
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

inline int gridFor(int n, int threads) {
    return (n + threads - 1) / threads;
}

void releaseProblem(SpGpuProblem *prob)
{
    if (prob == 0) return;
    if (prob->dSpmvBuffer) cudaFree(prob->dSpmvBuffer);
    if (prob->matA) cusparseDestroySpMat(prob->matA);
    if (prob->dnP) cusparseDestroyDnVec(prob->dnP);
    if (prob->dnQ) cusparseDestroyDnVec(prob->dnQ);
    if (prob->blasHandle) cublasDestroy(prob->blasHandle);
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
    prob->blasHandle = 0;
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
    CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dReduction, sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);
    CUDA_CHECK_GOTO(cudaMallocHost((void **)&prob->dReductionHost, sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);

    // cuSPARSE + cuBLAS handles.
    CUSPARSE_CHECK_GOTO(cusparseCreate(&prob->spHandle), "cusparseCreate", 5, msg, msgLen, fail);
    CUBLAS_CHECK_GOTO(cublasCreate(&prob->blasHandle), "cublasCreate", 6, msg, msgLen, fail);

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
    const double one = 1.0;

    // q = A p  (through cuSPARSE)
    if (spmv(prob, msg, msgLen) != 0) return 3;

    // denom = p . q
    CUBLAS_CHECK(cublasDdot(prob->blasHandle, n, prob->dP, 1, prob->dQ, 1, prob->dReduction),
                 "cublasDdot denom", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost),
               "reduce denom", 3, msg, msgLen);
    const double denom = prob->dReductionHost[0];
    *denomOut = denom;

    const double alpha = rho / denom;

    // x += alpha p ; r -= alpha q
    const double negalpha = -alpha;
    CUBLAS_CHECK(cublasDaxpy(prob->blasHandle, n, &alpha, prob->dP, 1, prob->dX, 1),
                 "cublasDaxpy x", 3, msg, msgLen);
    CUBLAS_CHECK(cublasDaxpy(prob->blasHandle, n, &negalpha, prob->dQ, 1, prob->dR, 1),
                 "cublasDaxpy r", 3, msg, msgLen);

    // rnrm = ||r||  (computed as sqrt(r . r) via cublasDdot to avoid the
    // cublasDnrm2 path; the two are numerically equivalent here)
    CUBLAS_CHECK(cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dR, 1, prob->dReduction),
                 "cublasDdot rnrm", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rnorm", 3, msg, msgLen);
    *rnormOut = std::sqrt(prob->dReductionHost[0]);

    // z = M^-1 r
    diagPrecondKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dDiag, prob->dR, prob->dZ, n);
    KERNEL_CHECK("diagPrecondKernel", 4, msg, msgLen);

    // rhoNew = r . z
    CUBLAS_CHECK(cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dZ, 1, prob->dReduction),
                 "cublasDdot rho", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rhoNew", 3, msg, msgLen);
    *rhoNewOut = prob->dReductionHost[0];

    // p = z + beta p
    const double beta = *rhoNewOut / rho;
    CUBLAS_CHECK(cublasDscal(prob->blasHandle, n, &beta, prob->dP, 1),
                 "cublasDscal p", 3, msg, msgLen);
    CUBLAS_CHECK(cublasDaxpy(prob->blasHandle, n, &one, prob->dZ, 1, prob->dP, 1),
                 "cublasDaxpy p", 3, msg, msgLen);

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

    // rho = r . z
    CUBLAS_CHECK(cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dZ, 1, prob->dReduction),
                 "cublasDdot rho", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rho", 3, msg, msgLen);
    *rhoOut = prob->dReductionHost[0];

    // p = z
    CUDA_CHECK(cudaMemcpy(prob->dP, prob->dZ, static_cast<size_t>(n) * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "copy z to p", 3, msg, msgLen);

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
    const double one = 1.0, mone = -1.0;

    // q = A x : the SpMV input descriptor dnP is bound to dP, so copy the
    // solution x into dP first, then multiply into dQ.
    CUDA_CHECK(cudaMemcpy(prob->dP, prob->dX, static_cast<size_t>(n) * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "copy x to p", 3, msg, msgLen);
    if (spmv(prob, msg, msgLen) != 0) return 3;

    // q = b - A x
    CUBLAS_CHECK(cublasDscal(prob->blasHandle, n, &mone, prob->dQ, 1),
                 "cublasDscal true residual", 3, msg, msgLen);
    CUBLAS_CHECK(cublasDaxpy(prob->blasHandle, n, &one, prob->dB, 1, prob->dQ, 1),
                 "cublasDaxpy true residual", 3, msg, msgLen);

    // ||q||  (sqrt(q . q) via cublasDdot)
    CUBLAS_CHECK(cublasDdot(prob->blasHandle, n, prob->dQ, 1, prob->dQ, 1, prob->dReduction),
                 "cublasDdot trueres", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost),
               "reduce true residual", 3, msg, msgLen);
    *normOut = std::sqrt(prob->dReductionHost[0]);

    CUDA_CHECK(cudaDeviceSynchronize(), "true residual sync", 4, msg, msgLen);
    return 0;
}

} // extern "C"
