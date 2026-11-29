#ifndef SparseGenGpuLinSolver_h
#define SparseGenGpuLinSolver_h

// Preconditioned conjugate gradient solver for the CSR sparse system. The PCG
// iteration is resident on the GPU (cuSPARSE SpMV + cuBLAS vector ops) whenever
// the backend is available; otherwise it runs a CPU path through the SOE's
// formAp / applyPreconditioner operators. Any GPU failure degrades silently to
// the CPU path.

#include <LinearSOESolver.h>

class SparseGenGpuLinSOE;
class Vector;
class Channel;
class FEM_ObjectBroker;

class SparseGenGpuLinSolver : public LinearSOESolver
{
public:
    // tolConv: PCG convergence tolerance on the relative residual.
    // maxIterations: hard cap; 0 selects the default max(100, 5*n).
    SparseGenGpuLinSolver(double tolConv = 1.0e-10, int maxIterations = 0);
    ~SparseGenGpuLinSolver();

    int solve();
    int setSize();
    int setLinearSOE(SparseGenGpuLinSOE &theSOE);

    int getNumIterations() const;
    double getRelativeResidual() const;

    int sendSelf(int commitTag, Channel &theChannel);
    int recvSelf(int commitTag, Channel &theChannel, FEM_ObjectBroker &theBroker);

private:
    // GPU-resident PCG solve. Returns -1 when the GPU path is unavailable (the
    // caller then runs the CPU path); otherwise the solve outcome code.
    int solveOnGPU(const Vector &b, Vector &x, int n);

    SparseGenGpuLinSOE *soe;
    double tolerance;
    int maxIterations;
    int lastIterations;
    double lastRelativeResidual;

    // Working vectors, allocated once in setSize() and reused across solve().
    Vector *r, *z, *p, *q;
};

#endif
