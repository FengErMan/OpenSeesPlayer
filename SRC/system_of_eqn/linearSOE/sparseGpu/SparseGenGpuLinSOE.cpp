// SparseGenGpuLinSOE.cpp - CSR sparse system with optional GPU offload.
//
// The CSR assembly follows SparseGenRowLinSOE (row-compacted storage with the
// diagonal stored first in each row), but this class is self-contained: it owns
// the arrays, provides a CPU matrix-vector operator and Jacobi preconditioner
// for the solver's fallback path, and can upload the assembled matrix to the
// GPU. The GPU path mirrors the EBE backend: the whole PCG iteration is
// resident on the device and only scalars cross the PCIe bus.

#include <SparseGenGpuLinSOE.h>
#include <SparseGenGpuLinSolver.h>

#include <Matrix.h>
#include <Graph.h>
#include <Vertex.h>
#include <VertexIter.h>

#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <OPS_Globals.h>

#include <cmath>

SparseGenGpuLinSOE::SparseGenGpuLinSOE(SparseGenGpuLinSolver &theSolver)
    : LinearSOE(theSolver, LinSOE_TAGS_SparseGenGpuLinSOE),
      size(0), nnz(0), A(0), B(0), X(0), colA(0), rowStartA(0),
      vectX(0), vectB(0), Asize(0), Bsize(0),
      gpuDirty(false), gpuUnusable(false), gpuTopologyKnown(false)
{
    theSolver.setLinearSOE(*this);
}

SparseGenGpuLinSOE::~SparseGenGpuLinSOE()
{
    if (A != 0) delete[] A;
    if (B != 0) delete[] B;
    if (X != 0) delete[] X;
    if (rowStartA != 0) delete[] rowStartA;
    if (colA != 0) delete[] colA;
    if (vectX != 0) delete vectX;
    if (vectB != 0) delete vectB;
}

int SparseGenGpuLinSOE::getNumEqn(void) const
{
    return size;
}

int SparseGenGpuLinSOE::setSize(Graph &theGraph)
{
    int result = 0;
    int oldSize = size;
    size = theGraph.getNumVertex();

    // Count non-zeros: each vertex contributes its adjacency plus the diagonal.
    Vertex *theVertex;
    int newNNZ = 0;
    VertexIter &theVertices = theGraph.getVertices();
    while ((theVertex = theVertices()) != 0) {
        const ID &theAdjacency = theVertex->getAdjacency();
        newNNZ += theAdjacency.Size() + 1;   // +1 for the diagonal entry
    }
    nnz = newNNZ;

    if (newNNZ > Asize) {
        if (A != 0) delete[] A;
        if (colA != 0) delete[] colA;
        A = new double[newNNZ];
        colA = new int[newNNZ];
        if (A == 0 || colA == 0) {
            opserr << "WARNING SparseGenGpuLinSOE::setSize - ran out of memory "
                      "for A and colA with nnz = " << newNNZ << endln;
            size = 0; Asize = 0; nnz = 0;
            return -1;
        }
        Asize = newNNZ;
    }

    // Zero the matrix.
    for (int i = 0; i < Asize; i++) A[i] = 0;

    if (size > Bsize) {
        if (B != 0) delete[] B;
        if (X != 0) delete[] X;
        if (rowStartA != 0) delete[] rowStartA;
        B = new double[size];
        X = new double[size];
        rowStartA = new int[size + 1];
        if (B == 0 || X == 0 || rowStartA == 0) {
            opserr << "WARNING SparseGenGpuLinSOE::setSize - ran out of memory "
                      "for vectors (size = " << size << ")" << endln;
            size = 0; Bsize = 0;
            return -1;
        }
        Bsize = size;
    }

    for (int j = 0; j < size; j++) { B[j] = 0; X[j] = 0; }

    if (size != oldSize) {
        if (vectX != 0) delete vectX;
        if (vectB != 0) delete vectB;
        vectX = new Vector(X, size);
        vectB = new Vector(B, size);
    }

    // Fill rowStartA and colA (diagonal placed first in each row, then the
    // adjacency sorted ascending).
    if (size != 0) {
        rowStartA[0] = 0;
        int lastLoc = 0;
        for (int a = 0; a < size; a++) {
            theVertex = theGraph.getVertexPtr(a);
            if (theVertex == 0) {
                opserr << "WARNING SparseGenGpuLinSOE::setSize - vertex " << a
                       << " not in graph; size set to 0" << endln;
                size = 0;
                return -1;
            }
            colA[lastLoc++] = theVertex->getTag();  // diagonal first
            const ID &theAdjacency = theVertex->getAdjacency();
            int idSize = theAdjacency.Size();
            int startLoc = lastLoc - 1;
            for (int i = 0; i < idSize; i++) {
                int row = theAdjacency(i);
                bool foundPlace = false;
                for (int j = startLoc; j < lastLoc; j++) {
                    if (colA[j] > row) {
                        for (int k = lastLoc; k > j; k--) colA[k] = colA[k - 1];
                        colA[j] = row;
                        foundPlace = true;
                        j = lastLoc;
                    }
                }
                if (!foundPlace) colA[lastLoc] = row;
                lastLoc++;
            }
            rowStartA[a + 1] = lastLoc;
        }
    }

    gpuDirty = true;
    gpuTopologyKnown = false;   // CSR structure changed: next upload is a full one

    // Invoke setSize() on the solver.
    LinearSOESolver *theSolver = this->getSolver();
    int solverOK = theSolver->setSize();
    if (solverOK < 0) {
        opserr << "WARNING SparseGenGpuLinSOE::setSize - solver failed setSize()"
               << endln;
        return solverOK;
    }
    return result;
}

int SparseGenGpuLinSOE::addA(const Matrix &m, const ID &id, double fact)
{
    if (fact == 0.0) return 0;

    int idSize = id.Size();
    if (idSize != m.noRows() && idSize != m.noCols()) {
        opserr << "SparseGenGpuLinSOE::addA - Matrix and ID not of similar sizes"
               << endln;
        return -1;
    }

    for (int i = 0; i < idSize; i++) {
        int row = id(i);
        if (row < size && row >= 0) {
            int startRowLoc = rowStartA[row];
            int endRowLoc = rowStartA[row + 1];
            for (int j = 0; j < idSize; j++) {
                int col = id(j);
                if (col < size && col >= 0) {
                    for (int k = startRowLoc; k < endRowLoc; k++) {
                        if (colA[k] == col) {
                            A[k] += fact * m(i, j);
                            k = endRowLoc;
                        }
                    }
                }
            }
        }
    }
    gpuDirty = true;
    return 0;
}

int SparseGenGpuLinSOE::addB(const Vector &v, const ID &id, double fact)
{
    if (fact == 0.0) return 0;

    int idSize = id.Size();
    if (idSize != v.Size()) {
        opserr << "SparseGenGpuLinSOE::addB - Vector and ID not of similar sizes"
               << endln;
        return -1;
    }

    if (fact == 1.0) {
        for (int i = 0; i < idSize; i++) {
            int pos = id(i);
            if (pos < size && pos >= 0) B[pos] += v(i);
        }
    } else if (fact == -1.0) {
        for (int i = 0; i < idSize; i++) {
            int pos = id(i);
            if (pos < size && pos >= 0) B[pos] -= v(i);
        }
    } else {
        for (int i = 0; i < idSize; i++) {
            int pos = id(i);
            if (pos < size && pos >= 0) B[pos] += v(i) * fact;
        }
    }
    return 0;
}

int SparseGenGpuLinSOE::setB(const Vector &v, double fact)
{
    if (fact == 0.0) return 0;

    if (v.Size() != size) {
        opserr << "WARNING SparseGenGpuLinSOE::setB - incompatible sizes " << size
               << " and " << v.Size() << endln;
        return -1;
    }

    if (fact == 1.0) {
        for (int i = 0; i < size; i++) B[i] = v(i);
    } else if (fact == -1.0) {
        for (int i = 0; i < size; i++) B[i] = -v(i);
    } else {
        for (int i = 0; i < size; i++) B[i] = v(i) * fact;
    }
    return 0;
}

void SparseGenGpuLinSOE::zeroA(void)
{
    double *Aptr = A;
    for (int i = 0; i < Asize; i++) *Aptr++ = 0;
    gpuDirty = true;
}

void SparseGenGpuLinSOE::zeroB(void)
{
    double *Bptr = B;
    for (int i = 0; i < size; i++) *Bptr++ = 0;
}

void SparseGenGpuLinSOE::setX(int loc, double value)
{
    if (loc < size && loc >= 0) X[loc] = value;
}

void SparseGenGpuLinSOE::setX(const Vector &x)
{
    if (x.Size() == size && vectX != 0) *vectX = x;
}

const Vector &SparseGenGpuLinSOE::getX(void)
{
    if (vectX == 0) {
        opserr << "FATAL SparseGenGpuLinSOE::getX - vectX == 0" << endln;
        exit(-1);
    }
    return *vectX;
}

const Vector &SparseGenGpuLinSOE::getB(void)
{
    if (vectB == 0) {
        opserr << "FATAL SparseGenGpuLinSOE::getB - vectB == 0" << endln;
        exit(-1);
    }
    return *vectB;
}

double SparseGenGpuLinSOE::normRHS(void)
{
    double norm = 0.0;
    for (int i = 0; i < size; i++) norm += B[i] * B[i];
    return std::sqrt(norm);
}

int SparseGenGpuLinSOE::formAp(const Vector &p, Vector &Ap)
{
    // Ap = A p in row-compacted form.
    if (p.Size() != size || Ap.Size() != size) return -1;

    // Each row accumulates its own dot product, so iterations are independent
    // and safe to parallelize. The reduction into Ap(row) touches a distinct
    // element per iteration, hence no data race. OpenMP is enabled when the
    // solver is built with -fopenmp (OPS_ENABLE_OPENMP, on by default).
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int row = 0; row < size; row++) {
        double sum = 0.0;
        int start = rowStartA[row];
        int end = rowStartA[row + 1];
        for (int k = start; k < end; k++) {
            sum += A[k] * p(colA[k]);
        }
        Ap(row) = sum;
    }
    return 0;
}

int SparseGenGpuLinSOE::applyPreconditioner(const Vector &r, Vector &z)
{
    if (r.Size() != size || z.Size() != size) return -1;

    for (int i = 0; i < size; i++) {
        // diag stores the inverse diagonal (1 / A_ii).
        z(i) = r(i) * diag[i];
    }
    return 0;
}

bool SparseGenGpuLinSOE::ensureGpuUploaded()
{
    if (gpuUnusable || size <= 0 || nnz <= 0) return false;
    if (!gpuDirty) return gpu.isAvailable();

    // Assemble the diagonal preconditioner (additive Jacobi). The diagonal of A
    // is the first entry of each CSR row (stored by setSize).
    diag.assign(size, 0.0);
    for (int row = 0; row < size; row++) {
        int k = rowStartA[row];
        if (k < rowStartA[row + 1] && colA[k] == row) {
            diag[row] = A[k];
        }
    }

    // Invert and clamp (rigid modes / non-SPD -> keep 1.0 as identity).
    std::vector<double> invDiag(size, 1.0);
    for (int i = 0; i < size; i++) {
        double d = diag[i];
        if (d > 0.0 && std::isfinite(d)) invDiag[i] = 1.0 / d;
        else invDiag[i] = 1.0;
    }
    diag.swap(invDiag);  // now diag holds 1/A_ii

    // The CSR structure (rowPtr/colInd) only changes in setSize(); zeroA/addA
    // only touch the values. When the topology is already on the device, reuse
    // the buffers and update only the values; otherwise do a full upload. If the
    // incremental update is unavailable (e.g. an old DLL without the
    // spgpu_cuda_update_values symbol), fall through to a full upload instead of
    // disabling the GPU path outright.
    bool updatedIncrementally = false;
    if (gpuTopologyKnown) {
        updatedIncrementally = gpu.updateValues(A, diag.data());
    }

    if (!updatedIncrementally) {
        if (!gpu.upload(size, nnz, A, rowStartA, colA, diag.data())) {
            gpuUnusable = true;   // sticky fallback for the rest of the analysis
            gpuDirty = false;
            return false;
        }
        gpuTopologyKnown = true;
    }
    gpuDirty = false;
    return true;
}

int SparseGenGpuLinSOE::sendSelf(int, Channel &) { return 0; }
int SparseGenGpuLinSOE::recvSelf(int, Channel &, FEM_ObjectBroker &) { return 0; }
