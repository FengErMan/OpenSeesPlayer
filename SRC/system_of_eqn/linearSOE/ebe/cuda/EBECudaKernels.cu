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
#include <vector>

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

    // Graph coloring for the atomic-free SpMV. dColorOf[c] is the color of
    // contribution c (0-based); dColorStart[color] is the first contribution
    // index of that color in the reordered array dColorIds, and
    // dColorStart[nColors] is the total. Contributions of the same color share
    // no DOF, so a single kernel launch per color can write outputs directly
    // (no atomicAdd); the inter-color boundary is a kernel-launch barrier.
    int nColors;
    int *dColorOf;      // length nContrib
    int *dColorStart;   // length nColors + 1
    int *dColorIds;     // length nContrib (contributions grouped by color)
    // Host-side copy of the color start offsets, so the launch loop can read
    // them without dereferencing the device pointer on the host.
    std::vector<int> hColorStart;   // length nColors + 1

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
// row because neighbouring elements share global DOFs. (Superseded by
// ebeSpmvColorKernel; kept for reference.)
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

// Atomic-free EBE SpMV using graph coloring. Contributions are grouped by
// color (see dColorIds / dColorStart); all contributions in one color share no
// DOF, so each writes its own rows with a plain store — no atomicAdd, no
// write conflict. The host launches this kernel once per color (the launch
// itself is the inter-color barrier). A single launch is also possible by
// looping colors inside the kernel with __threadfence() + a grid-wide barrier,
// but per-color launches are simpler and the color count is small (<= a dozen
// for a structured 3D brick mesh).
__global__ void ebeSpmvColorKernel(const double *__restrict__ blk,
                                   const int *__restrict__ gidx,
                                   const int *__restrict__ slotOff,
                                   const int *__restrict__ blkOff,
                                   const int *__restrict__ msz,
                                   const double *__restrict__ fact,
                                   const double *__restrict__ p,
                                   double *__restrict__ ap,
                                   const int *__restrict__ colorIds,
                                   int colorStart, int colorEnd)
{
    for (int idx = colorStart + blockIdx.x; idx < colorEnd; idx += gridDim.x) {
        const int c = colorIds[idx];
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
            // Same-color contributions are DOF-disjoint: a plain store is safe.
            ap[g[i]] += fc * sum;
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

// Launch the atomic-free colored SpMV: one kernel launch per color. Each
// launch covers the contiguous range [dColorStart[col], dColorStart[col+1]) of
// the reordered contribution list dColorIds. ap must already be zeroed.
void launchColoredSpmv(EbeProblem *prob, const double *p, double *ap)
{
    for (int col = 0; col < prob->nColors; ++col) {
        const int start = prob->hColorStart[col];
        const int end = prob->hColorStart[col + 1];
        const int nElem = end - start;
        if (nElem <= 0) continue;
        // One thread block per contribution (matching the pre-coloring kernel's
        // launch: nContrib blocks). This keeps the occupancy high — a color
        // group with nElem contributions gets nElem blocks, not a handful that
        // would serialize the contributions.
        ebeSpmvColorKernel<<<nElem, kThreadsPerBlock>>>(
            prob->dBlk, prob->dGidx, prob->dSlotOff, prob->dBlkOff,
            prob->dMsz, prob->dFact, p, ap, prob->dColorIds, start, end);
    }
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
    if (prob->dColorOf) cudaFree(prob->dColorOf);
    if (prob->dColorStart) cudaFree(prob->dColorStart);
    if (prob->dColorIds) cudaFree(prob->dColorIds);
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

// Upload the assembled EBE problem plus the preconditioner diagonal and the
// graph coloring. Returns 0 on success; `msg` receives a reason on failure.
// `diag` holds the assembled inverse diagonal 1/A_ii (length nDof).
// `colorOf` holds the 0-based color of each contribution (length nContrib) and
// `nColors` is the number of distinct colors (>=1, <= nContrib).
__declspec(dllexport) int ebe_cuda_create(void **out, int nDof, int nContrib,
                                         const int *slotOff, const int *blkOff,
                                         const int *msz, const int *gidx,
                                         const double *blk, const double *fact,
                                         const double *diag,
                                         const int *colorOf, int nColors,
                                         char *msg, int msgLen)
{
    if (out == 0) return 1;
    *out = 0;
    if (nDof <= 0 || nContrib <= 0 || slotOff == 0 || blkOff == 0 ||
        msz == 0 || gidx == 0 || blk == 0 || fact == 0 || diag == 0) {
        setMessage(msg, msgLen, "invalid problem description");
        return 2;
    }
    // The coloring is optional at the ABI level (a colorOf of null or a
    // non-positive nColors means "no coloring": the backend falls back to the
    // atomic scatter path). Validate it when present.
    if (colorOf != 0 && (nColors < 1 || nColors > nContrib)) {
        setMessage(msg, msgLen, "invalid graph coloring");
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
    prob->dColorOf = prob->dColorStart = prob->dColorIds = 0;
    prob->nColors = 0;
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

    // Upload the graph coloring and build the per-color contribution groups.
    if (colorOf != 0 && nColors >= 1) {
        prob->nColors = nColors;
        CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dColorOf, static_cast<size_t>(nContrib) * sizeof(int)),
                        "colorOf", 4, msg, msgLen, fail);
        CUDA_CHECK_GOTO(cudaMemcpy(prob->dColorOf, colorOf,
                                   static_cast<size_t>(nContrib) * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "colorOf", 4, msg, msgLen, fail);

        // Host-side bucket sort: colorStart[color] counts, then prefix-sum, then
        // scatter contribution indices into colorIds grouped by color.
        std::vector<int> colorStart(nColors + 1, 0);
        for (int c = 0; c < nContrib; ++c)
            colorStart[colorOf[c] + 1]++;
        for (int col = 0; col < nColors; ++col)
            colorStart[col + 1] += colorStart[col];
        std::vector<int> colorIds(nContrib);
        std::vector<int> fill = colorStart;
        for (int c = 0; c < nContrib; ++c) {
            const int col = colorOf[c];
            colorIds[fill[col]++] = c;
        }

        // Keep a host-side copy of the offsets for the launch loop.
        prob->hColorStart = colorStart;

        CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dColorStart, static_cast<size_t>(nColors + 1) * sizeof(int)),
                        "colorStart", 4, msg, msgLen, fail);
        CUDA_CHECK_GOTO(cudaMalloc((void **)&prob->dColorIds, static_cast<size_t>(nContrib) * sizeof(int)),
                        "colorIds", 4, msg, msgLen, fail);
        CUDA_CHECK_GOTO(cudaMemcpy(prob->dColorStart, colorStart.data(),
                                   static_cast<size_t>(nColors + 1) * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "colorStart", 4, msg, msgLen, fail);
        CUDA_CHECK_GOTO(cudaMemcpy(prob->dColorIds, colorIds.data(),
                                   static_cast<size_t>(nContrib) * sizeof(int),
                                   cudaMemcpyHostToDevice),
                        "colorIds", 4, msg, msgLen, fail);
    }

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

    // q = A p  (atomic-free colored SpMV; q must be zeroed first)
    CUDA_CHECK(cudaMemset(prob->dQ, 0, static_cast<size_t>(n) * sizeof(double)),
               "clear q", 3, msg, msgLen);
    if (prob->nColors >= 1)
        launchColoredSpmv(prob, prob->dP, prob->dQ);
    else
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

    // q = A x  (atomic-free colored SpMV)
    CUDA_CHECK(cudaMemset(prob->dQ, 0, static_cast<size_t>(n) * sizeof(double)),
               "clear q", 3, msg, msgLen);
    if (prob->nColors >= 1)
        launchColoredSpmv(prob, prob->dX, prob->dQ);
    else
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
