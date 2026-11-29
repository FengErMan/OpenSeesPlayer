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
    if (msg != 0 && msgLen > 0) {
        std::strncpy(msg, text, static_cast<size_t>(msgLen) - 1);
        msg[msgLen - 1] = '\0';
    }
}

void setCudaMessage(char *msg, int msgLen, const char *where, cudaError_t err)
{
    if (msg != 0 && msgLen > 0) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "%s: %s", where,
                      cudaGetErrorString(err));
    }
}

// Diagonal Jacobi preconditioner: z = (1/diag) * r, done per point.
__global__ void diagPrecondKernel(const double *__restrict__ diag,
                                  const double *__restrict__ r,
                                  double *__restrict__ z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double d = diag[i];
        z[i] = (d > 0.0) ? r[i] / d : 0.0;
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

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "cudaSetDevice", err); return 3; }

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
        err = cudaMalloc(copies[k].ptr, copies[k].bytes);
        if (err != cudaSuccess) { setCudaMessage(msg, msgLen, copies[k].name, err); releaseProblem(prob); return 4; }
        err = cudaMemcpy(*copies[k].ptr, copies[k].src, copies[k].bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { setCudaMessage(msg, msgLen, copies[k].name, err); releaseProblem(prob); return 4; }
    }

    // Resident vectors + reduction scratch.
    double **vecs[] = { &prob->dX, &prob->dR, &prob->dZ, &prob->dP, &prob->dQ, &prob->dB };
    for (size_t k = 0; k < sizeof(vecs) / sizeof(vecs[0]); ++k) {
        err = cudaMalloc((void **)vecs[k], static_cast<size_t>(nDof) * sizeof(double));
        if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "vector buffers", err); releaseProblem(prob); return 4; }
    }
    err = cudaMalloc((void **)&prob->dReduction, sizeof(double));
    if (err == cudaSuccess)
        err = cudaMallocHost((void **)&prob->dReductionHost, sizeof(double));
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "reduction buffers", err); releaseProblem(prob); return 4; }

    // cuSPARSE + cuBLAS handles.
    cusparseStatus_t sp = cusparseCreate(&prob->spHandle);
    if (sp != CUSPARSE_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseCreate: %d", sp);
        releaseProblem(prob); return 5;
    }
    cublasStatus_t bl = cublasCreate(&prob->blasHandle);
    if (bl != CUBLAS_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cublasCreate: %d", bl);
        releaseProblem(prob); return 6;
    }

    // Dense vector descriptors for the SpMV: input (p) and output (q). The
    // value pointers are fixed to the resident dP/dQ buffers, which the SpMV
    // always operates on.
    sp = cusparseCreateDnVec(&prob->dnP, nDof, prob->dP, CUDA_R_64F);
    if (sp != CUSPARSE_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseCreateDnVec(p): %d", sp);
        releaseProblem(prob); return 7;
    }
    sp = cusparseCreateDnVec(&prob->dnQ, nDof, prob->dQ, CUDA_R_64F);
    if (sp != CUSPARSE_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseCreateDnVec(q): %d", sp);
        releaseProblem(prob); return 7;
    }

    // CSR descriptor for A, 0-based, built once.
    sp = cusparseCreateCsr(&prob->matA, nDof, nDof, nnz,
                           prob->dRowPtr, prob->dColInd, prob->dVal,
                           CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                           CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    if (sp != CUSPARSE_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseCreateCsr: %d", sp);
        releaseProblem(prob); return 7;
    }

    // Size and allocate the persistent SpMV workspace.
    {
        const double alpha = 1.0, beta = 0.0;
        sp = cusparseSpMV_bufferSize(prob->spHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha, prob->matA, prob->dnP, &beta, prob->dnQ,
                                     CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                     &prob->spmvBufferSize);
        if (sp != CUSPARSE_STATUS_SUCCESS) {
            std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseSpMV_bufferSize: %d", sp);
            releaseProblem(prob); return 7;
        }
        if (prob->spmvBufferSize > 0) {
            cudaError_t err = cudaMalloc(&prob->dSpmvBuffer, prob->spmvBufferSize);
            if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "spmv buffer", err); releaseProblem(prob); return 4; }
        }
    }

    *out = prob;
    return 0;
}

__declspec(dllexport) void spgpu_cuda_destroy(void *handle)
{
    releaseProblem(static_cast<SpGpuProblem *>(handle));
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

    cudaError_t err = cudaMemcpy(prob->dB, b, static_cast<size_t>(nDof) * sizeof(double),
                                 cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "upload b", err); return 3; }

    err = cudaMemset(prob->dX, 0, static_cast<size_t>(nDof) * sizeof(double));
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "zero x", err); return 4; }
    return 0;
}

__declspec(dllexport) int spgpu_cuda_get_solution(void *handle, double *x, int nDof,
                                                  char *msg, int msgLen)
{
    SpGpuProblem *prob = static_cast<SpGpuProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (x == 0 || nDof != prob->nDof) { setMessage(msg, msgLen, "size mismatch"); return 2; }

    cudaError_t err = cudaMemcpy(x, prob->dX, static_cast<size_t>(nDof) * sizeof(double),
                                 cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "download x", err); return 3; }
    return 0;
}

// q = A p (CSR SpMV through cuSPARSE). Both p and q are the resident device
// vectors dP and dQ; the dense descriptors dnP/dnQ are already bound to them.
static int spmv(SpGpuProblem *prob, char *msg, int msgLen)
{
    const double alpha = 1.0, beta = 0.0;
    cusparseStatus_t st = cusparseSpMV(prob->spHandle,
                                       CUSPARSE_OPERATION_NON_TRANSPOSE,
                                       &alpha, prob->matA, prob->dnP, &beta, prob->dnQ,
                                       CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                                       prob->dSpmvBuffer);
    if (st != CUSPARSE_STATUS_SUCCESS) {
        std::snprintf(msg, static_cast<size_t>(msgLen), "cusparseSpMV: %d", st);
        return -1;
    }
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
    cublasStatus_t bl = cublasDdot(prob->blasHandle, n, prob->dP, 1, prob->dQ, 1, prob->dReduction);
    if (bl != CUBLAS_STATUS_SUCCESS) { std::snprintf(msg, msgLen, "cublasDdot denom: %d", bl); return 3; }
    cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost);
    const double denom = prob->dReductionHost[0];
    *denomOut = denom;

    const double alpha = rho / denom;

    // x += alpha p ; r -= alpha q
    const double negalpha = -alpha;
    cublasDaxpy(prob->blasHandle, n, &alpha, prob->dP, 1, prob->dX, 1);
    cublasDaxpy(prob->blasHandle, n, &negalpha, prob->dQ, 1, prob->dR, 1);

    // rnrm = ||r||  (computed as sqrt(r . r) via cublasDdot to avoid the
    // cublasDnrm2 path; the two are numerically equivalent here)
    bl = cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dR, 1, prob->dReduction);
    if (bl != CUBLAS_STATUS_SUCCESS) { std::snprintf(msg, msgLen, "cublasDdot rnrm: %d", bl); return 3; }
    cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost);
    *rnormOut = std::sqrt(prob->dReductionHost[0]);

    // z = M^-1 r
    diagPrecondKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dDiag, prob->dR, prob->dZ, n);

    // rhoNew = r . z
    bl = cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dZ, 1, prob->dReduction);
    if (bl != CUBLAS_STATUS_SUCCESS) { std::snprintf(msg, msgLen, "cublasDdot rho: %d", bl); return 3; }
    cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost);
    *rhoNewOut = prob->dReductionHost[0];

    // p = z + beta p
    const double beta = *rhoNewOut / rho;
    cublasDscal(prob->blasHandle, n, &beta, prob->dP, 1);
    cublasDaxpy(prob->blasHandle, n, &one, prob->dZ, 1, prob->dP, 1);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "pcg step sync", err); return 4; }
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
    cudaMemcpy(prob->dR, prob->dB, static_cast<size_t>(n) * sizeof(double),
               cudaMemcpyDeviceToDevice);

    // z = M^-1 r
    diagPrecondKernel<<<gridFor(n, kThreadsPerBlock), kThreadsPerBlock>>>(
        prob->dDiag, prob->dR, prob->dZ, n);

    // rho = r . z
    cublasStatus_t bl = cublasDdot(prob->blasHandle, n, prob->dR, 1, prob->dZ, 1, prob->dReduction);
    if (bl != CUBLAS_STATUS_SUCCESS) { std::snprintf(msg, msgLen, "cublasDdot rho: %d", bl); return 3; }
    cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost);
    *rhoOut = prob->dReductionHost[0];

    // p = z
    cudaMemcpy(prob->dP, prob->dZ, static_cast<size_t>(n) * sizeof(double),
               cudaMemcpyDeviceToDevice);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "pcg init sync", err); return 4; }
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
    cudaMemcpy(prob->dP, prob->dX, static_cast<size_t>(n) * sizeof(double),
               cudaMemcpyDeviceToDevice);
    if (spmv(prob, msg, msgLen) != 0) return 3;

    // q = b - A x
    cublasDscal(prob->blasHandle, n, &mone, prob->dQ, 1);
    cublasDaxpy(prob->blasHandle, n, &one, prob->dB, 1, prob->dQ, 1);

    // ||q||  (sqrt(q . q) via cublasDdot)
    cublasStatus_t bl = cublasDdot(prob->blasHandle, n, prob->dQ, 1, prob->dQ, 1, prob->dReduction);
    if (bl != CUBLAS_STATUS_SUCCESS) { std::snprintf(msg, msgLen, "cublasDdot trueres: %d", bl); return 3; }
    cudaMemcpy(prob->dReductionHost, prob->dReduction, sizeof(double), cudaMemcpyDeviceToHost);
    *normOut = std::sqrt(prob->dReductionHost[0]);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "true residual sync", err); return 4; }
    return 0;
}

} // extern "C"
