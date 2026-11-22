#ifndef EBEPCGSolver_h
#define EBEPCGSolver_h

#include <LinearSOESolver.h>

class EBELinSOE;
class Vector;
class Channel;
class FEM_ObjectBroker;

// Preconditioned conjugate gradient solver for the element-by-element system.
// Follows the structure of ConjugateGradientSolver: working vectors are
// member objects allocated in setSize() and reused by solve(), and solve()
// drives the iteration through the SOE's formAp() operator.
class EBEPCGSolver : public LinearSOESolver
{
public:
    // tolConv: PCG convergence tolerance on the relative residual.
    // maxIterations: hard cap; 0 selects the default max(100, 5*n).
    EBEPCGSolver(double tolConv = 1.0e-10, int maxIterations = 0);
    ~EBEPCGSolver() override;

    int solve() override;
    int setSize() override;
    int setLinearSOE(EBELinSOE &soe);
    int getNumIterations() const;
    double getRelativeResidual() const;
    int sendSelf(int commitTag, Channel &channel) override;
    int recvSelf(int commitTag, Channel &channel, FEM_ObjectBroker &broker) override;

private:
    EBELinSOE *soe;
    double tolerance;      // convergence tolerance
    int maxIterations;
    int lastIterations;
    double lastRelativeResidual;

    // Working vectors, allocated once in setSize() and reused across solve()
    // calls (matching ConjugateGradientSolver's pattern) so that repeated
    // Newton iterations do not re-allocate per call.
    Vector *r, *z, *p, *q;
};

#endif
