#include "EBELinSOE.h"
#include "EBEPCGSolver.h"

#include <Graph.h>
#include <OPS_Globals.h>
#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

EBELinSOE::EBELinSOE(EBEPCGSolver &solver, double tol)
    : LinearSOE(solver, LinSOE_TAGS_EBELinSOE), size(0), tolerance(tol),
      rhs(0), solution(0), lastAddError(0), preconditionerReady(false),
      cudaDirty(true), cudaUnusable(false), cudaTopologyKnown(false)
{ solver.setLinearSOE(*this); }

EBELinSOE::EBELinSOE()
    : LinearSOE(LinSOE_TAGS_EBELinSOE), size(0), tolerance(1.0e-10),
      rhs(0), solution(0), lastAddError(0), preconditionerReady(false),
      cudaDirty(true), cudaUnusable(false), cudaTopologyKnown(false) {}

EBELinSOE::~EBELinSOE() = default;
int EBELinSOE::getNumEqn() const { return size; }

int EBELinSOE::setSize(Graph &graph)
{
    size = graph.getNumVertex();
    rhs.resize(size); solution.resize(size);
    rhs.Zero(); solution.Zero();
    apBuffer.resize(size);
    contributions.clear(); preconditionerReady = false;
    cuda.release(); cudaDirty = true;
    cudaTopologyKnown = false;
    lastAddError = 0;
    LinearSOESolver *solver = getSolver();
    if (solver == 0) {
        opserr << "WARNING EBELinSOE::setSize - no solver set\n";
        return -1;
    }
    int solverOK = solver->setSize();
    if (solverOK < 0) {
        opserr << "WARNING EBELinSOE::setSize - solver failed setSize()\n";
        return solverOK;
    }
    return 0;
}

int EBELinSOE::addA(const Matrix &matrix, const ID &id, double fact)
{
    // Zero contribution: nothing to do (matches the reference operator).
    if (fact == 0.0) return 0;
    if (!std::isfinite(fact)) {
        opserr << "WARNING EBELinSOE::addA - scale factor must be finite" << endln;
        lastAddError = -1; return -1;
    }
    const int n = id.Size();
    // Front-load validation: square matrix matching the ID, and every
    // referenced equation in range. This runs once per contribution instead
    // of on every PCG iteration.
    if (matrix.noRows() != n || matrix.noCols() != n) {
        opserr << "WARNING EBELinSOE::addA - element matrix must be square and match ID" << endln;
        lastAddError = -1; return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (id(i) < 0) continue;         // constrained DOF is legal (skipped)
        if (id(i) >= size) {
            opserr << "WARNING EBELinSOE::addA - equation ID out of range" << endln;
            lastAddError = -1; return -1;
        }
    }

    Contribution c;
    // Deep-copy: the caller's matrix/ID are owned by a shared FE_Element
    // tangent buffer that is overwritten by the next element, so we must take
    // our own copy here. This is the EBE memory cost (E local matrices) and
    // remains far smaller than an assembled global A.
    c.matrix = matrix;
    c.id = id;
    c.fact = fact;

    // Build the compact active-DOF mapping once, here. The matrix-vector
    // product and the preconditioner then only iterate over active DOFs.
    c.activeGlobal.reserve(n);
    c.activeLocal.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (id(i) >= 0) {
            c.activeGlobal.push_back(id(i));
            c.activeLocal.push_back(i);
        }
    }
    contributions.push_back(std::move(c));
    preconditionerReady = false;
    cudaDirty = true;          // contribution list changed: device copy is stale
    return 0;
}

int EBELinSOE::addA(const Matrix &)
{ opserr << "WARNING EBELinSOE::addA - element equation IDs are required" << endln; lastAddError = -1; return -1; }
int EBELinSOE::addColA(const Vector &, int, double)
{ opserr << "WARNING EBELinSOE::addColA - not supported by EBE-PCG" << endln; lastAddError = -1; return -1; }

int EBELinSOE::addB(const Vector &v, const ID &id, double fact)
{
    // check for a quick return (matches DiagonalSOE::addB)
    if (fact == 0.0) return 0;
    if (v.Size() != id.Size()) return -1;
    for (int i = 0; i < id.Size(); ++i) {
        int equation = id(i);
        if (equation >= 0 && equation < size) rhs(equation) += fact * v(i);
        else if (equation >= size) return -1;
    }
    return 0;
}
int EBELinSOE::setB(const Vector &v, double fact)
{ if (v.Size() != size) return -1; for (int i=0;i<size;++i) rhs(i)=fact*v(i); return 0; }

void EBELinSOE::zeroA()
{
    contributions.clear(); preconditionerReady = false;
    // Do NOT release the device problem here: the topology (slot/blk/msz/gidx
    // layout) is fixed by the graph and does not change on re-assembly, so the
    // device buffers can be reused and only the values re-uploaded via
    // updateValues(). ensureCudaUploaded() decides full-upload vs. update by
    // comparing the new topology against the last one. Marking dirty is enough.
    cudaDirty = true;
    lastAddError = 0;
}
void EBELinSOE::zeroB() { rhs.Zero(); }
const Vector &EBELinSOE::getX() { return solution; }
const Vector &EBELinSOE::getB() { return rhs; }
double EBELinSOE::normRHS() { return rhs.Norm(); }
void EBELinSOE::setX(int loc, double v) { if (loc>=0 && loc<size) solution(loc)=v; }
void EBELinSOE::setX(const Vector &x) { if (x.Size()==size) solution=x; }

// EBE matrix-vector product y = A p, computed element-by-element without a
// global A. This is the CPU path; the GPU path drives the whole PCG iteration
// from EBEPCGSolver::solve and does not call this method. Each element's
// product is gathered into the shared local buffer and then scattered once,
// reducing random writes into the global vector.
int EBELinSOE::formAp(const Vector &p, Vector &Ap)
{
    if (p.Size()!=size || Ap.Size()!=size) return -1;

    Ap.Zero();
    for (const auto &c : contributions) {
        const Matrix &matrix = c.matrix;
        const int m = static_cast<int>(c.activeGlobal.size());
        const double fact = c.fact;
        for (int i = 0; i < m; ++i) {
            const int li = c.activeLocal[i];
            double sum = 0.0;
            for (int j = 0; j < m; ++j) {
                const int lj = c.activeLocal[j];
                sum += matrix(li, lj) * p(c.activeGlobal[j]);
            }
            apBuffer(c.activeGlobal[i]) = fact * sum;
        }
        for (int i = 0; i < m; ++i)
            Ap(c.activeGlobal[i]) += apBuffer(c.activeGlobal[i]);
    }
    return 0;
}

// Greedy graph coloring of the contributions. Two contributions that share at
// least one active DOF are adjacent and must receive different colors; within
// a color class no two contributions touch the same DOF, so the GPU SpMV can
// write each color class's output without atomic operations (one kernel launch
// per color provides the inter-color memory barrier).
//
// The conflict graph is built by hashing each active DOF to the set of
// contributions that reference it; contributions sharing a DOF are marked
// mutually conflicting, then a standard smallest-available-color pass assigns
// each contribution the lowest color not used by any already-colored conflict.
// The result is cudaColorOf[c] (0-based color of contribution c) and
// cudaNColors (total color count). This is O(N + sum_c m_c^2) worst case but is
// effectively O(N + sum_c m_c * avg_degree) in practice.
void EBELinSOE::buildColoring()
{
    const int nC = static_cast<int>(contributions.size());
    cudaColorOf.assign(nC, -1);
    cudaNColors = 0;
    if (nC == 0) return;

    // 1. Build the conflict graph as adjacency bitmasks. For each global DOF,
    //    collect the contributions that reference it; every pair among them is
    //    a conflict. Use a per-contribution bitset keyed by contribution index.
    std::vector<std::vector<int>> adj(nC);
    {
        // dof -> list of contributions touching it (first pass).
        std::unordered_map<int, std::vector<int>> dofUsers;
        dofUsers.reserve(static_cast<size_t>(size) / 4 + 16);
        for (int c = 0; c < nC; ++c) {
            const std::vector<int> &g = contributions[c].activeGlobal;
            for (int k = 0; k < static_cast<int>(g.size()); ++k)
                dofUsers[g[k]].push_back(c);
        }
        // For each DOF with >=2 users, add mutual conflicts (dedup via sort).
        for (auto &kv : dofUsers) {
            std::vector<int> &users = kv.second;
            if (users.size() < 2) continue;
            std::sort(users.begin(), users.end());
            users.erase(std::unique(users.begin(), users.end()), users.end());
            const int nu = static_cast<int>(users.size());
            for (int a = 0; a < nu; ++a)
                for (int b = a + 1; b < nu; ++b) {
                    adj[users[a]].push_back(users[b]);
                    adj[users[b]].push_back(users[a]);
                }
        }
    }
    // Dedup each adjacency list (sort + unique) for the coloring pass.
    for (int c = 0; c < nC; ++c) {
        std::vector<int> &a = adj[c];
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

    // 2. Greedy smallest-available-color, ordered by descending degree so the
    //    high-degree contributions are colored first (fewer total colors).
    std::vector<int> order(nC);
    for (int c = 0; c < nC; ++c) order[c] = c;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return adj[a].size() > adj[b].size();
    });

    std::vector<char> used(nC, 0);   // colors used by already-colored neighbours
    int maxColor = 0;
    for (int oi = 0; oi < nC; ++oi) {
        const int c = order[oi];
        for (int nb : adj[c]) {
            const int cc = cudaColorOf[nb];
            if (cc >= 0) used[cc] = 1;
        }
        int color = 0;
        while (color < nC && used[color]) ++color;
        cudaColorOf[c] = color;
        if (color > maxColor) maxColor = color;
        // reset the used flags touched in this iteration
        for (int nb : adj[c]) {
            const int cc = cudaColorOf[nb];
            if (cc >= 0) used[cc] = 0;
        }
    }
    cudaNColors = maxColor + 1;
    // TEMP diagnostic: report the coloring result once per assembly.
    opserr << "EBELinSOE: graph coloring produced " << cudaNColors
           << " colors for " << nC << " contributions" << endln;
}

// Assemble the flattened EBE problem + the assembled inverse-diagonal
// preconditioner onto the GPU. Returns true when the device holds a current
// copy of the contributions (so the solver can run the GPU PCG path); false
// means the solver must use the CPU path.
//
// The element blocks are flattened into contiguous row-major buffers so the
// kernel sees one dense m x m block per contribution. This flattening, and the
// preconditioner diagonal assembly, happen once per assembly, not once per PCG
// iteration.
bool EBELinSOE::ensureCudaUploaded()
{
    if (cudaUnusable || size <= 0) return false;
    const int nC = static_cast<int>(contributions.size());
    if (nC <= 0) return false;

    if (cudaDirty) {
        // Accumulate the flattened sizes in a wider type and validate against
        // INT_MAX before they are used as int offsets/sizes. On very large
        // models blkTotal += m*m (or slotTotal += m) could overflow a 32-bit
        // int and silently wrap, producing wrong buffer sizes and indices.
        long long slotTotal = 0, blkTotal = 0;
        cudaSlotOff.assign(nC + 1, 0);
        cudaBlkOff.assign(nC + 1, 0);
        cudaMsz.resize(nC);
        cudaFact.resize(nC);

        for (int c = 0; c < nC; ++c) {
            const Contribution &cc = contributions[c];
            const int m = static_cast<int>(cc.activeGlobal.size());
            cudaSlotOff[c] = static_cast<int>(slotTotal);
            cudaBlkOff[c] = static_cast<int>(blkTotal);
            cudaMsz[c] = m;
            cudaFact[c] = cc.fact;
            slotTotal += m;
            blkTotal += static_cast<long long>(m) * m;
            if (slotTotal > std::numeric_limits<int>::max() ||
                blkTotal > std::numeric_limits<int>::max()) {
                opserr << "EBELinSOE: EBE problem too large for the CUDA backend "
                       << "(flattened offsets exceed INT_MAX) - using the CPU path"
                       << endln;
                cudaUnusable = true;
                cudaDirty = false;
                return false;
            }
        }
        cudaSlotOff[nC] = static_cast<int>(slotTotal);
        cudaBlkOff[nC] = static_cast<int>(blkTotal);

        // Graph-coloring of the contributions for the atomic-free GPU SpMV.
        // The coloring depends only on the connectivity (activeGlobal sets), so
        // it is topology — recomputed alongside the other topology arrays.
        buildColoring();

        cudaGidx.resize(slotTotal);
        cudaBlk.resize(blkTotal);
        for (int c = 0; c < nC; ++c) {
            const Contribution &cc = contributions[c];
            const int m = cudaMsz[c];
            const int so = cudaSlotOff[c];
            const int bo = cudaBlkOff[c];
            for (int k = 0; k < m; ++k)
                cudaGidx[so + k] = cc.activeGlobal[k];
            // Compact m x m block over the active DOFs of this contribution;
            // rows/columns of constrained DOFs are simply not stored.
            for (int i = 0; i < m; ++i) {
                const int li = cc.activeLocal[i];
                for (int j = 0; j < m; ++j)
                    cudaBlk[bo + i * m + j] = cc.matrix(li, cc.activeLocal[j]);
            }
        }

        // Assemble the diagonal preconditioner: sum the local diagonal
        // contributions into the global diagonal, then invert (additive Jacobi,
        // matching applyPreconditioner). Clamp non-positive / non-finite
        // diagonals to 1.0 so the preconditioner stays usable.
        std::vector<double> diagSum(size, 0.0);
        for (int c = 0; c < nC; ++c) {
            const Contribution &cc = contributions[c];
            const int m = cudaMsz[c];
            for (int k = 0; k < m; ++k) {
                const int g = cc.activeGlobal[k];
                const int li = cc.activeLocal[k];
                diagSum[g] += cc.fact * cc.matrix(li, li);
            }
        }
        cudaDiag.assign(size, 1.0);
        for (int g = 0; g < size; ++g) {
            double d = diagSum[g];
            if (d > 0.0 && std::isfinite(d))
                cudaDiag[g] = 1.0 / d;
            else
                cudaDiag[g] = 1.0;   // rigid modes / non-SPD local block
        }

        // Decide between a full re-upload (topology changed or first upload)
        // and an incremental value update (topology unchanged). The topology is
        // the slot/blk/msz/gidx layout, which only depends on the graph and the
        // per-contribution active-DOF mapping — not on the matrix values.
        bool sameTopology =
            cudaTopologyKnown &&
            cudaSlotOff == cudaLastSlotOff &&
            cudaBlkOff == cudaLastBlkOff &&
            cudaMsz == cudaLastMsz &&
            cudaGidx == cudaLastGidx;

        // Fast path (topology unchanged): reuse the device buffers, update only
        // the values. If the incremental update is unavailable (e.g. an old DLL
        // that does not export ebe_cuda_update_values), fall through to the full
        // upload() below instead of disabling the GPU path outright.
        bool updatedIncrementally = false;
        if (sameTopology) {
            updatedIncrementally =
                cuda.updateValues(cudaBlk.data(), cudaFact.data(), cudaDiag.data());
        }

        if (!updatedIncrementally) {
            // Full path: (re)allocate and upload everything, and remember the
            // topology for the next assembly. This is also the fallback when the
            // incremental update is not supported, so a mixed old/new DLL build
            // keeps working on the GPU rather than silently degrading to CPU.
            if (!cuda.upload(size, nC, cudaSlotOff.data(), cudaBlkOff.data(),
                             cudaMsz.data(), cudaGidx.data(), cudaBlk.data(),
                             cudaFact.data(), cudaDiag.data(),
                             cudaColorOf.data(), cudaNColors)) {
                cudaUnusable = true;   // fall back for the rest of the analysis
                cudaDirty = false;
                return false;
            }
            cudaLastSlotOff = cudaSlotOff;
            cudaLastBlkOff = cudaBlkOff;
            cudaLastMsz = cudaMsz;
            cudaLastGidx = cudaGidx;
            cudaTopologyKnown = true;
        }
        // (Incremental-update success needs no further action: the device
        // already holds the current values and topology from the prior upload.)
        cudaDirty = false;
    }
    return true;
}

// Build the diagonal Jacobi preconditioner: assemble the global diagonal by
// summing each element's local diagonal contribution (a_ii * fact), then store
// the inverse 1/A_ii in cpuDiag. This matches the GPU path (ensureCudaUploaded)
// exactly, so a GPU->CPU fallback uses the identical preconditioner. Zero /
// negative / non-finite diagonals are clamped to 1.0 so the preconditioner
// stays usable for the SPD systems this solver targets.
int EBELinSOE::buildPreconditioner()
{
    // Assemble the global diagonal (sum over contributions sharing each DOF).
    std::vector<double> diagSum(size, 0.0);
    for (const auto &c : contributions) {
        const int m = static_cast<int>(c.activeGlobal.size());
        for (int i = 0; i < m; ++i) {
            const int g = c.activeGlobal[i];
            const int li = c.activeLocal[i];
            double d = c.fact * c.matrix(li, li);
            if (!std::isfinite(d)) {
                opserr << "WARNING EBELinSOE - non-finite diagonal entry" << endln;
                return -1;
            }
            diagSum[g] += d;
        }
    }

    // Invert (clamping non-positive / non-finite diagonals to 1.0).
    cpuDiag.assign(size, 1.0);
    for (int g = 0; g < size; ++g) {
        double d = diagSum[g];
        if (d > 0.0 && std::isfinite(d))
            cpuDiag[g] = 1.0 / d;
        else
            cpuDiag[g] = 1.0;   // rigid modes / non-SPD local block
    }

    preconditionerReady = true;
    return 0;
}

// z = M^{-1} r with M = diagonal Jacobi. cpuDiag stores the assembled inverse
// diagonal 1/A_ii, so z = cpuDiag * r (identical to the GPU kernel).
int EBELinSOE::applyPreconditioner(const Vector &r, Vector &z)
{
    if (r.Size() != size || z.Size() != size) return -1;
    if (!preconditionerReady && buildPreconditioner() < 0) return -1;

    for (int g = 0; g < size; ++g)
        z(g) = r(g) * cpuDiag[g];
    return 0;
}

int EBELinSOE::setSolver(EBEPCGSolver &solver)
{ if(solver.setLinearSOE(*this)<0)return -1; return LinearSOE::setSolver(solver); }
int EBELinSOE::sendSelf(int, Channel &) { return -1; }
int EBELinSOE::recvSelf(int, Channel &, FEM_ObjectBroker &) { return -1; }
