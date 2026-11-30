/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
** ****************************************************************** */
//
// EBECudaKernels.cu - CUDA backend for the element-by-element PCG solver.
//
// The whole preconditioned-conjugate-gradient iteration is resident on the
// GPU: the EBE matrix-vector product (ebeSpmvKernel), the diagonal Jacobi
// preconditioner, and every vector operation (axpy / dot / norm / copy / zero)
// run on the device, so only the reduction scalars (rho, denominator, residual
// norm) cross the PCIe bus once per iteration, plus the right-hand side once
// per solve and the solution once at the end.
//
//     (A p)_g = sum over contributions c, over active DOF i of c with g = g_i
//               fact_c * sum_j A_c(li, lj) * p(g_j)
//
// Build notes
// -----------
// This file is compiled by nvcc into a standalone DLL (ebeCuda.dll) and loaded
// at run time by EBECudaAccelerator.cpp. The OpenSees executable itself is
// built with MinGW, which cannot host nvcc, so the CUDA code and the solver
// communicate exclusively through the plain C ABI declared below. Only the
// CUDA runtime is used, statically linked, so the DLL depends on nothing but
// the driver.
//
// All contributions are dense m x m blocks (m = number of active DOFs of the
// contribution), stored contiguously in row-major order. The preconditioner is
// a plain diagonal: the preconditioner diagonal is the assembled (summed over
// contributions) inverse diagonal, computed by the host and uploaded once.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>

#include "../../CudaErrorCheck.h"

namespace {

const int kThreadsPerBlock = 256;
const int kReductionBlocks = 256;   // max blocks for the dot-product reduction

struct EbeProblem {
    int nDof;
    int nContrib;
    int threads;
    int totalSlots;   // slotOff[nContrib]  (total gidx entries)
    int totalBlk;     // blkOff[nContrib]   (total block doubles)
    int *dSlotOff;
    int *dBlkOff;
    int *dMsz;
    int *dGidx;
    double *dBlk;
    double *dFact;

    // Preconditioner diagonal (assembled 1/diag), length nDof.
    double *dDiag;

    // Resident PCG vectors, length nDof each.
    double *dX;   // solution increment
    double *dR;   // residual
    double *dZ;   // preconditioned residual
    double *dP;   // search direction
    double *dQ;   // A p
    double *dB;   // right-hand side

    // Scratch for block-parallel reductions.
    double *dReduction;
    double *dReductionHost;   // pinned host copy for the final reduction
};

void setMessage(char *msg, int msgLen, const char *text)
{
    cecSetMessage(msg, msgLen, text);
}

void setCudaMessage(char *msg, int msgLen, const char *where, cudaError_t err)
{
    cecSetCudaMessage(msg, msgLen, where, err);
}

// ---------------------------------------------------------------------------
// Element-by-element y = A p
// ---------------------------------------------------------------------------

// One thread block per contribution, one thread per active row. The local
// product is gathered in registers, then scattered with a single atomicAdd per
// row because neighbouring elements share global DOFs.
__global__ void ebeSpmvKernel(const double *__restrict__ blk,
                              const int *__restrict__ gidx,
                              const int *__restrict__ slotOff,
                              const int *__restrict__ blkOff,
                              const int *__restrict__ msz,
                              const double *__restrict__ fact,
                              const double *__restrict__ p,
                              double *__restrict__ ap,
                              int nContrib)
{
    for (int c = blockIdx.x; c < nContrib; c += gridDim.x) {
        const int m = msz[c];
        if (m <= 0) continue;

        const double * __restrict__ A = blk + blkOff[c];
        const int * __restrict__ g = gidx + slotOff[c];
        const double fc = fact[c];

        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            const double *row = A + static_cast<long long>(i) * m;
            double sum = 0.0;
            for (int j = 0; j < m; ++j)
                sum += row[j] * p[g[j]];
            if (sum != 0.0)
                atomicAdd(&ap[g[i]], fc * sum);
        }
    }
}

// ---------------------------------------------------------------------------
// Vector primitives
// ---------------------------------------------------------------------------

__global__ void vecZeroKernel(double *v, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = 0.0;
}

__global__ void vecCopyKernel(const double *__restrict__ src,
                              double *__restrict__ dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// y = a * x + b * y
__global__ void vecAxpyKernel(double a, const double *__restrict__ x, double b,
                              double *__restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b * y[i];
}

// Block-parallel dot product; each block reduces its slice into dReduction.
__global__ void vecDotKernel(const double *__restrict__ x,
                             const double *__restrict__ y,
                             double *__restrict__ partial, int n)
{
    extern __shared__ double smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    double sum = 0.0;
    for (; i < n; i += gridDim.x * blockDim.x)
        sum += x[i] * y[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = smem[0];
}

// Sum-of-squares partial (for the 2-norm), same block reduction pattern.
__global__ void vecNorm2Kernel(const double *__restrict__ x,
                               double *__restrict__ partial, int n)
{
    extern __shared__ double smem[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    double sum = 0.0;
    for (; i < n; i += gridDim.x * blockDim.x)
        sum += x[i] * x[i];
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = smem[0];
}

// Diagonal Jacobi preconditioner: diag stores the assembled inverse diagonal
// (1 / A_ii), so z = diag * r (matches the host-side upload in EBELinSOE.cpp).
__global__ void vecPrecondKernel(const double *__restrict__ diag,
                                 const double *__restrict__ r,
                                 double *__restrict__ z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = diag[i] * r[i];
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

inline int gridFor(int n, int threads) {
    return (n + threads - 1) / threads;
}

inline int reductionGrid(int n, int threads) {
    int blocks = gridFor(n, threads);
    if (blocks > kReductionBlocks) blocks = kReductionBlocks;
    if (blocks < 1) blocks = 1;
    return blocks;
}

// Reduce the per-block partials (blocks entries) to a single scalar.
double finishReduction(EbeProblem *prob, int blocks)
{
    double total = 0.0;
    for (int i = 0; i < blocks; ++i)
        total += prob->dReductionHost[i];
    return total;
}

void releaseProblem(EbeProblem *prob)
{
    if (prob == 0) return;
    if (prob->dSlotOff) cudaFree(prob->dSlotOff);
    if (prob->dBlkOff) cudaFree(prob->dBlkOff);
    if (prob->dMsz) cudaFree(prob->dMsz);
    if (prob->dGidx) cudaFree(prob->dGidx);
    if (prob->dBlk) cudaFree(prob->dBlk);
    if (prob->dFact) cudaFree(prob->dFact);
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

// Upload the assembled EBE problem plus the preconditioner diagonal. Returns 0
// on success; `msg` receives a reason on failure. `diag` holds the assembled
// inverse diagonal 1/A_ii (length nDof).
__declspec(dllexport) int ebe_cuda_create(void **out, int nDof, int nContrib,
                                         const int *slotOff, const int *blkOff,
                                         const int *msz, const int *gidx,
                                         const double *blk, const double *fact,
                                         const double *diag,
                                         char *msg, int msgLen)
{
    if (out == 0) return 1;
    *out = 0;
    if (nDof <= 0 || nContrib <= 0 || slotOff == 0 || blkOff == 0 ||
        msz == 0 || gidx == 0 || blk == 0 || fact == 0 || diag == 0) {
        setMessage(msg, msgLen, "invalid problem description");
        return 2;
    }

    CUDA_CHECK(cudaSetDevice(0), "cudaSetDevice", 3, msg, msgLen);

    int _cec_ret = 0;

    EbeProblem *prob = new EbeProblem();
    prob->nDof = nDof;
    prob->nContrib = nContrib;
    prob->threads = kThreadsPerBlock;
    prob->totalSlots = slotOff[nContrib];
    prob->totalBlk = blkOff[nContrib];
    prob->dSlotOff = prob->dBlkOff = prob->dMsz = prob->dGidx = 0;
    prob->dBlk = prob->dFact = prob->dDiag = 0;
    prob->dX = prob->dR = prob->dZ = prob->dP = prob->dQ = prob->dB = 0;
    prob->dReduction = 0;
    prob->dReductionHost = 0;

    const int totalSlots = prob->totalSlots;
    const int totalBlk = prob->totalBlk;

    struct { void **ptr; size_t bytes; const void *src; const char *name; } copies[] = {
        {(void **)&prob->dSlotOff, static_cast<size_t>(nContrib + 1) * sizeof(int), slotOff, "slotOff"},
        {(void **)&prob->dBlkOff, static_cast<size_t>(nContrib + 1) * sizeof(int), blkOff, "blkOff"},
        {(void **)&prob->dMsz, static_cast<size_t>(nContrib) * sizeof(int), msz, "msz"},
        {(void **)&prob->dGidx, static_cast<size_t>(totalSlots) * sizeof(int), gidx, "gidx"},
        {(void **)&prob->dBlk, static_cast<size_t>(totalBlk) * sizeof(double), blk, "blk"},
        {(void **)&prob->dFact, static_cast<size_t>(nContrib) * sizeof(double), fact, "fact"},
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
    CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dReduction, static_cast<size_t>(kReductionBlocks) * sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);
    CUDA_CHECK_GOTO(cudaMallocHost((void **)&prob->dReductionHost, static_cast<size_t>(kReductionBlocks) * sizeof(double)),
                    "reduction buffers", 4, msg, msgLen, fail);

    *out = prob;
    return 0;

fail:
    releaseProblem(prob);
    return _cec_ret;
}

__declspec(dllexport) void ebe_cuda_destroy(void *handle)
{
    releaseProblem(static_cast<EbeProblem *>(handle));
}

// Update only the values that change when the tangent is re-assembled without
// a topology change: the element blocks, the per-contribution factors and the
// preconditioner diagonal. The slot/blk/msz/gidx layout (topology) is unchanged,
// so the already-allocated device buffers are reused and only these arrays are
// copied. Returns 0 on success. The caller must have created the problem with
// the same nDof/nContrib/slotOff/blkOff/msz/gidx as before.
__declspec(dllexport) int ebe_cuda_update_values(void *handle,
                                                 const double *blk,
                                                 const double *fact,
                                                 const double *diag,
                                                 char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (blk == 0 || fact == 0 || diag == 0) {
        setMessage(msg, msgLen, "null update arrays"); return 2;
    }

    CUDA_CHECK(cudaMemcpy(prob->dBlk, blk,
                          static_cast<size_t>(prob->totalBlk) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "update blk", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dFact, fact,
                          static_cast<size_t>(prob->nContrib) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "update fact", 3, msg, msgLen);
    CUDA_CHECK(cudaMemcpy(prob->dDiag, diag,
                          static_cast<size_t>(prob->nDof) * sizeof(double),
                          cudaMemcpyHostToDevice),
               "update diag", 3, msg, msgLen);
    return 0;
}

// Name of the CUDA device in use, for one-time diagnostics on the host side.
__declspec(dllexport) int ebe_cuda_device_name(char *buf, int bufLen)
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
__declspec(dllexport) int ebe_cuda_begin_solve(void *handle, const double *b,
                                               int nDof, char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (b == 0 || nDof != prob->nDof) { setMessage(msg, msgLen, "size mismatch"); return 2; }

    cudaError_t err = cudaMemcpy(prob->dB, b, static_cast<size_t>(nDof) * sizeof(double),
                                 cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { setCudaMessage(msg, msgLen, "upload b", err); return 3; }

    int g = gridFor(nDof, prob->threads);
    vecZeroKernel<<<g, prob->threads>>>(prob->dX, nDof);
    KERNEL_CHECK("zero x", 4, msg, msgLen);
    return 0;
}

// Download the solution x back to the host.
__declspec(dllexport) int ebe_cuda_get_solution(void *handle, double *x, int nDof,
                                                char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (x == 0 || nDof != prob->nDof) { setMessage(msg, msgLen, "size mismatch"); return 2; }

    CUDA_CHECK(cudaMemcpy(x, prob->dX, static_cast<size_t>(nDof) * sizeof(double),
                          cudaMemcpyDeviceToHost),
               "download x", 3, msg, msgLen);
    return 0;
}

// One PCG iteration. Given the current rho (r . z of the previous step), the
// function advances x, r, z, p, q and returns the new scalars. Returns 0 on
// success.
//
//   q     = A p
//   denom = p . q
//   alpha = rho / denom
//   x    += alpha p
//   r    -= alpha q
//   rnrm  = ||r||_2
//   z     = M^-1 r
//   rhoNew = r . z
//   beta   = rhoNew / rho
//   p     = z + beta p
//
// The caller (host side) decides convergence from rnrm and returns denom to
// detect the non-SPD case.
__declspec(dllexport) int ebe_cuda_pcg_step(void *handle, double rho,
                                            double *denomOut, double *rnormOut,
                                            double *rhoNewOut,
                                            char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (denomOut == 0 || rnormOut == 0 || rhoNewOut == 0) {
        setMessage(msg, msgLen, "null scalar output"); return 2;
    }

    const int n = prob->nDof;
    const int t = prob->threads;

    // q = A p
    CUDA_CHECK(cudaMemset(prob->dQ, 0, static_cast<size_t>(n) * sizeof(double)),
               "clear q", 3, msg, msgLen);
    ebeSpmvKernel<<<prob->nContrib, prob->threads>>>(
        prob->dBlk, prob->dGidx, prob->dSlotOff, prob->dBlkOff, prob->dMsz,
        prob->dFact, prob->dP, prob->dQ, prob->nContrib);

    // denom = p . q
    int blocks = reductionGrid(n, t);
    vecDotKernel<<<blocks, t, t * sizeof(double)>>>(prob->dP, prob->dQ,
                                                    prob->dReduction, n);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(blocks) * sizeof(double), cudaMemcpyDeviceToHost),
               "reduce denom", 3, msg, msgLen);
    const double denom = finishReduction(prob, blocks);
    *denomOut = denom;

    const double alpha = rho / denom;

    // x += alpha p ; r -= alpha q
    vecAxpyKernel<<<gridFor(n, t), t>>>(alpha, prob->dP, 1.0, prob->dX, n);
    vecAxpyKernel<<<gridFor(n, t), t>>>(-alpha, prob->dQ, 1.0, prob->dR, n);

    // rnrm = ||r||
    vecNorm2Kernel<<<blocks, t, t * sizeof(double)>>>(prob->dR, prob->dReduction, n);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(blocks) * sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rnorm", 3, msg, msgLen);
    const double rnorm = std::sqrt(finishReduction(prob, blocks));
    *rnormOut = rnorm;

    // z = M^-1 r
    vecPrecondKernel<<<gridFor(n, t), t>>>(prob->dDiag, prob->dR, prob->dZ, n);

    // rhoNew = r . z
    vecDotKernel<<<blocks, t, t * sizeof(double)>>>(prob->dR, prob->dZ,
                                                    prob->dReduction, n);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(blocks) * sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rhoNew", 3, msg, msgLen);
    const double rhoNew = finishReduction(prob, blocks);
    *rhoNewOut = rhoNew;

    // p = z + beta p  (new search direction); leave z intact.
    const double beta = rhoNew / rho;
    vecAxpyKernel<<<gridFor(n, t), t>>>(1.0, prob->dZ, beta, prob->dP, n);

    KERNEL_CHECK("pcg step kernels", 4, msg, msgLen);

    // A single synchronize at the end of the step (all copies above are
    // blocking except the kernel launches, which we flush here).
    CUDA_CHECK(cudaDeviceSynchronize(), "pcg step sync", 5, msg, msgLen);

    return 0;
}

// Initialize the iteration: z = M^-1 r (with r = b), rho = r . z, p = z.
// Assumes ebe_cuda_begin_solve already uploaded b and zeroed x. Returns 0.
__declspec(dllexport) int ebe_cuda_pcg_init(void *handle, double *rhoOut,
                                            char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (rhoOut == 0) { setMessage(msg, msgLen, "null scalar output"); return 2; }

    const int n = prob->nDof;
    const int t = prob->threads;

    // r = b (b is already resident; copy it into r)
    vecCopyKernel<<<gridFor(n, t), t>>>(prob->dB, prob->dR, n);

    // z = M^-1 r
    vecPrecondKernel<<<gridFor(n, t), t>>>(prob->dDiag, prob->dR, prob->dZ, n);

    // rho = r . z
    int blocks = reductionGrid(n, t);
    vecDotKernel<<<blocks, t, t * sizeof(double)>>>(prob->dR, prob->dZ,
                                                    prob->dReduction, n);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(blocks) * sizeof(double), cudaMemcpyDeviceToHost),
               "reduce rho", 3, msg, msgLen);
    const double rho = finishReduction(prob, blocks);
    *rhoOut = rho;

    // p = z
    vecCopyKernel<<<gridFor(n, t), t>>>(prob->dZ, prob->dP, n);

    CUDA_CHECK(cudaDeviceSynchronize(), "pcg init sync", 4, msg, msgLen);
    return 0;
}

// Compute the true residual q = b - A x, then its 2-norm. Used by the host for
// the convergence guard. Returns 0.
__declspec(dllexport) int ebe_cuda_true_residual(void *handle, double *normOut,
                                                 char *msg, int msgLen)
{
    EbeProblem *prob = static_cast<EbeProblem *>(handle);
    if (prob == 0) { setMessage(msg, msgLen, "null handle"); return 1; }
    if (normOut == 0) { setMessage(msg, msgLen, "null scalar output"); return 2; }

    const int n = prob->nDof;
    const int t = prob->threads;

    // q = A x
    CUDA_CHECK(cudaMemset(prob->dQ, 0, static_cast<size_t>(n) * sizeof(double)),
               "clear q", 3, msg, msgLen);
    ebeSpmvKernel<<<prob->nContrib, prob->threads>>>(
        prob->dBlk, prob->dGidx, prob->dSlotOff, prob->dBlkOff, prob->dMsz,
        prob->dFact, prob->dX, prob->dQ, prob->nContrib);

    // q = b - A x  (write into q: q = 1.0*b + (-1.0)*q)
    vecAxpyKernel<<<gridFor(n, t), t>>>(1.0, prob->dB, -1.0, prob->dQ, n);

    // ||q||
    int blocks = reductionGrid(n, t);
    vecNorm2Kernel<<<blocks, t, t * sizeof(double)>>>(prob->dQ, prob->dReduction, n);
    CUDA_CHECK(cudaMemcpy(prob->dReductionHost, prob->dReduction,
                          static_cast<size_t>(blocks) * sizeof(double), cudaMemcpyDeviceToHost),
               "reduce true residual", 3, msg, msgLen);
    *normOut = std::sqrt(finishReduction(prob, blocks));

    CUDA_CHECK(cudaDeviceSynchronize(), "true residual sync", 4, msg, msgLen);
    return 0;
}

} // extern "C"
