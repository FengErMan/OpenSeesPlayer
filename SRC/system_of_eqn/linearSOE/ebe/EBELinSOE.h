#ifndef EBELinSOE_h
#define EBELinSOE_h

#include <LinearSOE.h>
#include <LinearSOESolver.h>
#include <Vector.h>
#include <ID.h>
#include <Matrix.h>
#include <EBECudaAccelerator.h>
#include <vector>

class EBEPCGSolver;
class Graph;
class Channel;
class FEM_ObjectBroker;
class AnalysisModel;

// EBE system: element-by-element, matrix-free. Unlike a profile/full SOE that
// assembles a global A, this system stores one local matrix per contribution
// and computes y = A p as a sum of element products. Local matrices and IDs
// are OWNED (deep-copied) at addA time because OpenSees reuses a shared
// FE_Element tangent buffer across elements of the same DOF count; borrowing
// those pointers would alias every element's matrix to the last one assembled.
//
// Each contribution also builds, once at addA time, a compact active-DOF
// mapping (global equations with ID >= 0) plus a local->global map, so the
// matrix-vector operator and the diagonal preconditioner iterate only over
// active DOFs with no negative-ID branching in the inner loops.
class EBELinSOE : public LinearSOE
{
public:
    // tolConv: PCG convergence tolerance (relative residual).
    EBELinSOE(EBEPCGSolver &solver, double tolConv = 1.0e-10);
    EBELinSOE();
    ~EBELinSOE() override;

    int getNumEqn() const override;
    int setSize(Graph &graph) override;
    int addA(const Matrix &matrix, const ID &id, double fact = 1.0) override;
    int addA(const Matrix &matrix) override;
    int addColA(const Vector &col, int colIndex, double fact = 1.0) override;
    int addB(const Vector &vector, const ID &id, double fact = 1.0) override;
    int setB(const Vector &vector, double fact = 1.0) override;
    void zeroA() override;
    void zeroB() override;
    const Vector &getX() override;
    const Vector &getB() override;
    double normRHS() override;
    void setX(int loc, double value) override;
    void setX(const Vector &x) override;

    int formAp(const Vector &p, Vector &Ap) override;
    int applyPreconditioner(const Vector &r, Vector &z);
    int setSolver(EBEPCGSolver &solver);
    int sendSelf(int commitTag, Channel &channel) override;
    int recvSelf(int commitTag, Channel &channel, FEM_ObjectBroker &broker) override;

    // Assemble the flattened EBE problem + preconditioner diagonal onto the GPU
    // (called lazily by the solver at the start of a solve). Returns true when
    // the device holds a current copy of the contributions; false means the
    // solver must run the CPU path.
    bool ensureCudaUploaded();
    EBECudaAccelerator &cudaAccelerator() { return cuda; }

private:
    int size;
    double tolerance;      // PCG convergence tolerance (kept in sync with solver)
    Vector rhs;
    Vector solution;
    int lastAddError;

    struct Contribution {
        // Owned local matrix and ID (deep-copied at addA time).
        Matrix matrix;
        ID id;
        double fact;

        // Compact active-DOF mapping. For the k-th active DOF:
        //   activeGlobal[k] = id(activeLocal[k]), and activeGlobal[k] >= 0.
        std::vector<int> activeGlobal;
        std::vector<int> activeLocal;
    };
    std::vector<Contribution> contributions;

    // Shared scatter buffer, resized in setSize, reused by formAp to avoid
    // per-call allocation and to gather one element's product before a single
    // scatter-add into the global vector.
    Vector apBuffer;

    bool preconditionerReady;
    std::vector<double> cpuDiag;   // assembled inverse diagonal 1/A_ii (CPU path)
    int buildPreconditioner();

    // Optional GPU path for the whole PCG iteration. The element blocks are
    // flattened into contiguous arrays and uploaded lazily, only when the
    // contribution list changed since the previous solve; between Newton
    // iterations only the RHS / solution / reduction scalars cross the PCIe
    // bus. Any failure falls back to the CPU path, so the solver never depends
    // on CUDA being present.
    EBECudaAccelerator cuda;
    bool cudaDirty;
    bool cudaUnusable;      // sticky: the GPU path failed, keep using the CPU
    bool cudaTopologyKnown; // true once a topology has been uploaded (for the
                            // incremental-update fast path)
    std::vector<int> cudaSlotOff;
    std::vector<int> cudaBlkOff;
    std::vector<int> cudaMsz;
    std::vector<int> cudaGidx;
    std::vector<double> cudaBlk;
    std::vector<double> cudaFact;
    std::vector<double> cudaDiag;   // assembled inverse diagonal 1/A_ii
    std::vector<int> cudaColorOf;   // graph-coloring class of each contribution
    int cudaNColors;                // number of distinct colors (<= nContrib)

    // Snapshot of the topology (slot/blk/msz/gidx) from the last full upload,
    // used to detect a pure value update (topology unchanged) versus a full
    // re-upload (topology changed) on the next assembly.
    std::vector<int> cudaLastSlotOff;
    std::vector<int> cudaLastBlkOff;
    std::vector<int> cudaLastMsz;
    std::vector<int> cudaLastGidx;

    // Build the greedy graph coloring of the contributions (two contributions
    // sharing an active DOF must get different colors), stored in cudaColorOf /
    // cudaNColors. Used to eliminate the atomicAdd scatter in the GPU SpMV.
    void buildColoring();

    friend class EBEPCGSolver;
};

#endif
