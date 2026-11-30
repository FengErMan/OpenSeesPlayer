#include <SparseGenGpuLinSolver.h>

#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <OPS_Globals.h>
#include <Vector.h>

#include <SparseGenGpuLinSOE.h>

#include <algorithm>
#include <cmath>
#include <limits>

SparseGenGpuLinSolver::SparseGenGpuLinSolver(double tolConv, int maxIter)
    : LinearSOESolver(SOLVER_TAGS_SparseGenGpuLinSolver),
      soe(nullptr),
      tolerance(tolConv),
      maxIterations(maxIter),
      lastIterations(0),
      lastRelativeResidual(0.0),
      r(0), z(0), p(0), q(0)
{
}

SparseGenGpuLinSolver::~SparseGenGpuLinSolver()
{
    if (r != 0) delete r;
    if (z != 0) delete z;
    if (p != 0) delete p;
    if (q != 0) delete q;
}

int SparseGenGpuLinSolver::setLinearSOE(SparseGenGpuLinSOE &s)
{
    soe = &s;
    return 0;
}

int SparseGenGpuLinSolver::setSize()
{
    lastIterations = 0;
    lastRelativeResidual = 0.0;

    if (soe == 0) {
        opserr << "SparseGenGpuLinSolver::setSize - no SOE set" << endln;
        return -1;
    }
    int n = soe->getNumEqn();
    if (n <= 0) {
        opserr << "SparseGenGpuLinSolver::setSize - n <= 0" << endln;
        return -1;
    }

    if (r != 0 && r->Size() != n) {
        delete r; delete z; delete p; delete q;
        r = 0; z = 0; p = 0; q = 0;
    }
    if (r == 0) {
        r = new Vector(n);
        z = new Vector(n);
        p = new Vector(n);
        q = new Vector(n);
        if (r == 0 || z == 0 || p == 0 || q == 0) {
            opserr << "SparseGenGpuLinSolver::setSize - out of memory" << endln;
            if (r != 0) delete r;
            if (z != 0) delete z;
            if (p != 0) delete p;
            if (q != 0) delete q;
            r = 0; z = 0; p = 0; q = 0;
            return -2;
        }
    }
    return 0;
}

int SparseGenGpuLinSolver::getNumIterations() const { return lastIterations; }
double SparseGenGpuLinSolver::getRelativeResidual() const { return lastRelativeResidual; }
int SparseGenGpuLinSolver::sendSelf(int, Channel &) { return -1; }
int SparseGenGpuLinSolver::recvSelf(int, Channel &, FEM_ObjectBroker &) { return -1; }

int SparseGenGpuLinSolver::solve()
{
    if (soe == 0) return -1;
    if (r == 0) return -1;  // setSize not called, or failed

    int n = soe->getNumEqn();
    if (n <= 0 || !(tolerance > 0.0) || !std::isfinite(tolerance)) return -1;

    Vector &x = *soe->vectX;
    const Vector &b = soe->getB();

    // OpenSees solves the incremental Newton equation A du = R each solve();
    // the increment must start from zero.
    x.Zero();

    // Prefer the GPU path. Any failure inside returns -1 and falls back below.
    int gpuRc = solveOnGPU(b, x, n);
    if (gpuRc >= 0) return gpuRc;

    // The GPU path may have downloaded a partial solution x before returning -1
    // (the true-residual-disagrees branch copies the current x back). The CPU
    // fallback below restarts from a zero solution with r = b, so any partial x
    // left behind would corrupt the increment. Re-zero it before proceeding.
    x.Zero();

    // --- CPU fallback path ---
    *r = b;
    double normB = b.Norm();
    if (!std::isfinite(normB)) return -1;

    lastIterations = 0;
    lastRelativeResidual = normB == 0.0 ? 0.0 : 1.0;
    if (normB == 0.0) return 0;  // trivial right-hand side

    double residualScale = std::max(normB, 1.0e-300);

    if (soe->applyPreconditioner(*r, *z) < 0) return -2;
    *p = *z;
    double rho = *r ^ *z;
    if (!(rho > 0.0) || !std::isfinite(rho)) {
        opserr << "WARNING SparseGenGpuLinSolver - initial preconditioned "
                  "residual is non-positive; system is not SPD" << endln;
        return -2;
    }

    int limit = maxIterations > 0 ? maxIterations
                                  : static_cast<int>(std::min<long long>(
                                        std::numeric_limits<int>::max(),
                                        std::max<long long>(100, 5LL * n)));

    for (int k = 0; k < limit; ++k) {
        if (soe->formAp(*p, *q) < 0) return -1;
        double denom = *p ^ *q;
        if (!(denom > 0.0) || !std::isfinite(denom)) {
            opserr << "WARNING SparseGenGpuLinSolver - p^T A p is non-positive; "
                      "tangent is not SPD" << endln;
            return -3;
        }
        double alpha = rho / denom;
        if (!std::isfinite(alpha)) return -3;
        x.addVector(1.0, *p, alpha);
        r->addVector(1.0, *q, -alpha);
        lastIterations = k + 1;
        lastRelativeResidual = r->Norm() / residualScale;
        if (!std::isfinite(lastRelativeResidual)) return -3;

        if (lastRelativeResidual <= tolerance) {
            // True-residual guard.
            if (soe->formAp(x, *q) < 0) return -1;
            q->addVector(1.0, b, -1.0);  // q = b - A x
            lastRelativeResidual = q->Norm() / residualScale;
            if (lastRelativeResidual <= tolerance) return 0;
            // Disagree: restart from the true residual.
            *r = *q;
            if (soe->applyPreconditioner(*r, *z) < 0) return -2;
            rho = *r ^ *z;
            if (!(rho > 0.0) || !std::isfinite(rho)) return -3;
            *p = *z;
            continue;
        }

        if (soe->applyPreconditioner(*r, *z) < 0) return -2;
        double rhoNew = *r ^ *z;
        if (!(rhoNew > 0.0) || !std::isfinite(rhoNew)) return -3;
        double beta = rhoNew / rho;
        p->addVector(beta, *z, 1.0);  // p = z + beta p
        rho = rhoNew;
    }

    opserr << "WARNING SparseGenGpuLinSolver - no convergence after " << limit
           << " iterations; relative residual = " << lastRelativeResidual << endln;
    return -4;
}

// GPU-resident PCG solve. Returns -1 when the GPU path is unavailable; the
// caller then runs the CPU path. Otherwise the solve outcome code.
int SparseGenGpuLinSolver::solveOnGPU(const Vector &b, Vector &x, int n)
{
    if (!soe->ensureGpuUploaded()) return -1;

    SparseGenGpuAccelerator &gpu = soe->gpuAccelerator();
    const double *bData = &(const_cast<Vector &>(b))(0);
    double *xData = &x(0);

    if (!gpu.beginSolve(bData, n)) return -1;

    double normB = b.Norm();
    if (!std::isfinite(normB)) return -1;

    lastIterations = 0;
    lastRelativeResidual = normB == 0.0 ? 0.0 : 1.0;
    if (normB == 0.0) {
        if (!gpu.getSolution(xData, n)) return -1;
        return 0;
    }
    double residualScale = std::max(normB, 1.0e-300);

    double rho = 0.0;
    if (!gpu.pcgInit(&rho)) return -1;
    if (!(rho > 0.0) || !std::isfinite(rho)) {
        opserr << "WARNING SparseGenGpuLinSolver - initial preconditioned "
                  "residual is non-positive; system is not SPD" << endln;
        return -2;
    }

    int limit = maxIterations > 0 ? maxIterations
                                  : static_cast<int>(std::min<long long>(
                                        std::numeric_limits<int>::max(),
                                        std::max<long long>(100, 5LL * n)));

    for (int k = 0; k < limit; ++k) {
        double denom = 0.0, rnorm = 0.0, rhoNew = 0.0;
        if (!gpu.pcgStep(rho, &denom, &rnorm, &rhoNew)) return -1;

        if (!(denom > 0.0) || !std::isfinite(denom)) {
            opserr << "WARNING SparseGenGpuLinSolver - p^T A p is non-positive; "
                      "tangent is not SPD" << endln;
            return -3;
        }

        lastIterations = k + 1;
        lastRelativeResidual = rnorm / residualScale;
        if (!std::isfinite(lastRelativeResidual)) return -3;

        if (lastRelativeResidual <= tolerance) {
            double trueNorm = 0.0;
            if (!gpu.trueResidual(&trueNorm)) return -1;
            lastRelativeResidual = trueNorm / residualScale;
            if (lastRelativeResidual <= tolerance) {
                if (!gpu.getSolution(xData, n)) return -1;
                return 0;
            }
            // True residual disagrees: fall back to the CPU path with the
            // current x copied back.
            if (!gpu.getSolution(xData, n)) return -1;
            return -1;
        }

        if (!(rhoNew > 0.0) || !std::isfinite(rhoNew)) return -3;
        rho = rhoNew;
    }

    opserr << "WARNING SparseGenGpuLinSolver - no convergence after " << limit
           << " iterations; relative residual = " << lastRelativeResidual << endln;
    return -4;
}
