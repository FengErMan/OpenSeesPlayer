#include "EBEPCGSolver.h"

#include <Channel.h>
#include <FEM_ObjectBroker.h>
#include <OPS_Globals.h>
#include <Vector.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "EBELinSOE.h"

EBEPCGSolver::EBEPCGSolver(double tolConv, int maxIter)
    : LinearSOESolver(SOLVER_TAGS_EBEPCGSolver),
      soe(nullptr),
      tolerance(tolConv),
      maxIterations(maxIter),
      lastIterations(0),
      lastRelativeResidual(0.0),
      r(0),
      z(0),
      p(0),
      q(0) {}

EBEPCGSolver::~EBEPCGSolver() {
  if (r != 0) delete r;
  if (z != 0) delete z;
  if (p != 0) delete p;
  if (q != 0) delete q;
}

int EBEPCGSolver::setLinearSOE(EBELinSOE& s) {
  soe = &s;
  return 0;
}

int EBEPCGSolver::setSize() {
  lastIterations = 0;
  lastRelativeResidual = 0.0;

  if (soe == 0) {
    opserr << "EBEPCGSolver::setSize() - no EBELinSOE set\n";
    return -1;
  }
  int n = soe->getNumEqn();
  if (n <= 0) {
    opserr << "EBEPCGSolver::setSize() - n <= 0\n";
    return -1;
  }

  // Allocate / resize the working vectors once (ConjugateGradientSolver
  // pattern) so repeated solve() calls do not re-allocate.
  if (r != 0 && r->Size() != n) {
    delete r;
    delete z;
    delete p;
    delete q;
    r = 0;
    z = 0;
    p = 0;
    q = 0;
  }
  if (r == 0) {
    r = new Vector(n);
    z = new Vector(n);
    p = new Vector(n);
    q = new Vector(n);
    if (r == 0 || z == 0 || p == 0 || q == 0) {
      opserr << "EBEPCGSolver::setSize() - out of memory\n";
      if (r != 0) delete r;
      if (z != 0) delete z;
      if (p != 0) delete p;
      if (q != 0) delete q;
      r = 0;
      z = 0;
      p = 0;
      q = 0;
      return -2;
    }
  }
  return 0;
}

int EBEPCGSolver::getNumIterations() const { return lastIterations; }
double EBEPCGSolver::getRelativeResidual() const {
  return lastRelativeResidual;
}
int EBEPCGSolver::sendSelf(int, Channel&) { return -1; }
int EBEPCGSolver::recvSelf(int, Channel&, FEM_ObjectBroker&) { return -1; }

int EBEPCGSolver::solve() {
  if (soe == 0) return -1;
  if (r == 0) return -1;  // setSize not called, or failed

  int n = soe->getNumEqn();
  if (n <= 0 || soe->lastAddError < 0 || !(tolerance > 0.0) ||
      !std::isfinite(tolerance))
    return -1;

  Vector& x = soe->solution;
  const Vector& b = soe->getB();

  // OpenSees solves the incremental Newton equation A * du = R each time
  // solve() is called; the increment du must start from zero, not carry over
  // the previous increment. Cross-step acceleration is handled by the
  // integrator, not by the linear solver.
  x.Zero();

  // Prefer the GPU path: the whole PCG iteration is resident on the device and
  // only scalars cross the PCIe bus. Any failure inside it falls back to the
  // CPU implementation below (the GPU solve returns 0 only on success or on a
  // legitimate solve outcome; -1 means "unavailable, run the CPU path").
  int gpuRc = solveOnGPU(b, x, n);
  if (gpuRc >= 0) return gpuRc;

  // The GPU path may have downloaded a partial solution x before returning -1
  // (the true-residual-disagrees branch copies the current x back). The CPU
  // fallback below restarts from a zero solution with r = b, so any partial x
  // left behind would corrupt the increment. Re-zero it before proceeding.
  x.Zero();

  *r = b;
  double normB = b.Norm();
  if (!std::isfinite(normB)) return -1;

  lastIterations = 0;
  lastRelativeResidual = normB == 0.0 ? 0.0 : 1.0;
  if (normB == 0.0) {
    return 0;  // trivial right-hand side
  }

  // Floor the residual denominator so near-zero RHS (pure mass/inertia terms)
  // does not destabilize the relative measure.
  double residualScale = std::max(normB, 1.0e-300);

  if (soe->applyPreconditioner(*r, *z) < 0) return -2;
  *p = *z;
  double rho = *r ^ *z;
  if (!(rho > 0.0) || !std::isfinite(rho)) {
    opserr << "WARNING EBEPCGSolver - initial preconditioned residual is "
              "non-positive; system is not SPD"
           << endln;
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
      opserr << "WARNING EBEPCGSolver - p^T A p is non-positive; tangent is "
                "not SPD"
             << endln;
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
      // Recompute the true residual b - A x to guard against rounding drift in
      // the recursive residual. Only accept convergence if the true residual
      // also meets the tolerance.
      if (soe->formAp(x, *q) < 0) return -1;
      q->addVector(1.0, b, -1.0);  // q = b - A x
      lastRelativeResidual = q->Norm() / residualScale;
      if (lastRelativeResidual <= tolerance) {
        return 0;
      }
      // True residual disagrees: restart the search direction from the true
      // residual and continue.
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
    p->addVector(beta, *z, 1.0);  // p = z + beta * p
    rho = rhoNew;
  }

  opserr << "WARNING EBEPCGSolver - no convergence after " << limit
         << " iterations; relative residual = " << lastRelativeResidual
         << endln;
  return -4;
}

// GPU-resident PCG solve. Returns:
//   -1   : GPU path unavailable (no DLL, no device, upload failed, or a runtime
//          failure) — the caller must run the CPU implementation;
//   other: the solve outcome (0 success, -2/-3/-4 the same failure codes as
//          the CPU path).
int EBEPCGSolver::solveOnGPU(const Vector& b, Vector& x, int n)
{
  if (!soe->ensureCudaUploaded()) return -1;

  EBECudaAccelerator& cuda = soe->cudaAccelerator();
  // Vector's const operator() returns double by value, so take the address of
  // the non-const accessor to reach the underlying contiguous array (b is not
  // modified here; the cast only selects the accessor overload).
  const double* bData = &(const_cast<Vector&>(b))(0);
  double* xData = &x(0);

  if (!cuda.beginSolve(bData, n)) return -1;

  // normB: compute on the host from b (cheap, once) to keep the relative
  // residual criterion identical to the CPU path.
  double normB = b.Norm();
  if (!std::isfinite(normB)) return -1;

  lastIterations = 0;
  lastRelativeResidual = normB == 0.0 ? 0.0 : 1.0;
  if (normB == 0.0) {
    if (!cuda.getSolution(xData, n)) return -1;
    return 0;
  }
  double residualScale = std::max(normB, 1.0e-300);

  double rho = 0.0;
  if (!cuda.pcgInit(&rho)) return -1;
  if (!(rho > 0.0) || !std::isfinite(rho)) {
    opserr << "WARNING EBEPCGSolver - initial preconditioned residual is "
              "non-positive; system is not SPD"
           << endln;
    return -2;
  }

  int limit = maxIterations > 0 ? maxIterations
                                : static_cast<int>(std::min<long long>(
                                      std::numeric_limits<int>::max(),
                                      std::max<long long>(100, 5LL * n)));

  for (int k = 0; k < limit; ++k) {
    double denom = 0.0, rnorm = 0.0, rhoNew = 0.0;
    if (!cuda.pcgStep(rho, &denom, &rnorm, &rhoNew)) return -1;

    if (!(denom > 0.0) || !std::isfinite(denom)) {
      opserr << "WARNING EBEPCGSolver - p^T A p is non-positive; tangent is "
                "not SPD"
             << endln;
      return -3;
    }

    lastIterations = k + 1;
    lastRelativeResidual = rnorm / residualScale;
    if (!std::isfinite(lastRelativeResidual)) return -3;

    if (lastRelativeResidual <= tolerance) {
      // True-residual guard, computed on the device.
      double trueNorm = 0.0;
      if (!cuda.trueResidual(&trueNorm)) return -1;
      lastRelativeResidual = trueNorm / residualScale;
      if (lastRelativeResidual <= tolerance) {
        if (!cuda.getSolution(xData, n)) return -1;
        return 0;
      }
      // True residual disagrees: restart from the true residual. The device
      // has b - A x in its q buffer after trueResidual; re-initialize the
      // iteration from there. For simplicity (and because this path is rare),
      // fall back to the CPU path with the current x copied back.
      if (!cuda.getSolution(xData, n)) return -1;
      return -1;  // let the CPU path finish from the current x
    }

    if (!(rhoNew > 0.0) || !std::isfinite(rhoNew)) return -3;
    rho = rhoNew;
  }

  opserr << "WARNING EBEPCGSolver - no convergence after " << limit
         << " iterations; relative residual = " << lastRelativeResidual
         << endln;
  return -4;
}
