#ifndef SparseGenGpuLinSOE_h
#define SparseGenGpuLinSOE_h

// Written: OpenSees EBE-PCG project
//
// SparseGenGpuLinSOE stores the linear system A x = b in row-compacted (CSR)
// sparse form, exactly like SparseGenRowLinSOE, but is self-contained: it owns
// its CSR arrays, exposes a CPU matrix-vector operator (formAp) and a diagonal
// Jacobi preconditioner, and can push the assembled matrix to the GPU through
// SparseGenGpuAccelerator. The paired solver (SparseGenGpuLinSolver) runs the
// whole PCG iteration on the GPU and falls back to the CPU path on any failure.

#include <LinearSOE.h>
#include <Vector.h>
#include <ID.h>
#include <Matrix.h>
#include <SparseGenGpuAccelerator.h>
#include <vector>

class SparseGenGpuLinSolver;
class Graph;
class Channel;
class FEM_ObjectBroker;

class SparseGenGpuLinSOE : public LinearSOE
{
public:
    SparseGenGpuLinSOE(SparseGenGpuLinSolver &theSolver);
    ~SparseGenGpuLinSOE();

    int getNumEqn(void) const;
    int setSize(Graph &theGraph);
    int addA(const Matrix &, const ID &, double fact = 1.0);
    int addB(const Vector &, const ID &, double fact = 1.0);
    int setB(const Vector &, double fact = 1.0);

    void zeroA(void);
    void zeroB(void);

    const Vector &getX(void);
    const Vector &getB(void);
    double normRHS(void);

    void setX(int loc, double value);
    void setX(const Vector &x);

    // CPU matrix-vector operator y = A p (row-compacted), used by the solver's
    // CPU fallback path. Iterates only over stored non-zeros.
    int formAp(const Vector &p, Vector &Ap);

    // Diagonal Jacobi preconditioner z = M^-1 r, additive diagonal.
    int applyPreconditioner(const Vector &r, Vector &z);

    int sendSelf(int commitTag, Channel &theChannel);
    int recvSelf(int commitTag, Channel &theChannel, FEM_ObjectBroker &theBroker);

    // --- GPU bridge ---
    // Assemble the preconditioner diagonal and upload the CSR matrix once per
    // assembly; between Newton iterations only RHS/solution cross the bus.
    // Returns true when the device holds a current copy of the matrix.
    bool ensureGpuUploaded();
    SparseGenGpuAccelerator &gpuAccelerator() { return gpu; }

    // Accessors for the solver (CSR arrays + sizes).
    int getNnz() const { return nnz; }
    const double *getA() const { return A; }
    const int *getRowStartA() const { return rowStartA; }
    const int *getColA() const { return colA; }
    const Vector &getSolution() const { return *vectX; }

    friend class SparseGenGpuLinSolver;

private:
    int size;            // order of A
    int nnz;             // number of stored non-zeros in A
    double *A, *B, *X;   // 1d arrays for A, B and X
    int *colA, *rowStartA; // CSR column indices and row pointers
    Vector *vectX;
    Vector *vectB;
    int Asize, Bsize;

    // Diagonal preconditioner cache (1/A_ii after assembly).
    std::vector<double> diag;

    // Optional GPU path.
    SparseGenGpuAccelerator gpu;
    bool gpuDirty;          // assembly changed since last upload
    bool gpuUnusable;       // sticky: GPU path failed, keep using the CPU
    bool gpuTopologyKnown;  // true once the CSR structure has been uploaded
                            // (setSize resets it, zeroA/addA leave it intact)
};

#endif
