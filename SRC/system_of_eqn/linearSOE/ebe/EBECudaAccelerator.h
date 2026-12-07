#ifndef EBECudaAccelerator_h
#define EBECudaAccelerator_h

// Runtime bridge between the MinGW-built solver and the nvcc-built CUDA
// backend (ebeCuda.dll).
//
// OpenSees is built with MinGW, which cannot host nvcc, so the CUDA kernels are
// compiled into a separate DLL and reached through a plain C ABI. The library
// is loaded lazily, on the first solve, and every failure mode (no DLL, no
// NVIDIA device, upload error) degrades silently to the CPU path so that the
// solver keeps working on any machine.
//
// The whole PCG iteration is resident on the device: the EBE problem and the
// preconditioner diagonal are uploaded once per assembly, and only the right
// hand side / solution / reduction scalars cross the PCIe bus.
//
// Setting the environment variable OPENSEES_EBE_CUDA to 0/off/false disables
// the backend, which makes A/B comparisons against the CPU path trivial.
class EBECudaAccelerator
{
public:
    EBECudaAccelerator();
    ~EBECudaAccelerator();

    // Push the assembled element-by-element problem and the preconditioner
    // diagonal to the device.
    //   slotOff[nContrib+1] : offsets into gidx (start slot of each contribution)
    //   blkOff[nContrib+1]  : offsets into blk  (start of each dense m x m block)
    //   msz[nContrib]       : active DOF count per contribution
    //   gidx[slotOff[last]] : global equation index of each active slot
    //   blk[blkOff[last]]   : dense row-major local blocks
    //   fact[nContrib]      : per-contribution scale factor
    //   diag[nDof]          : preconditioner inverse diagonal (1/A_ii)
    //   colorOf[nContrib]   : graph-coloring class of each contribution (0-based)
    //   nColors             : number of distinct colors (>=1, <= nContrib)
    // Returns false when the GPU path is unavailable, in which case the caller
    // must fall back to the CPU path.
    bool upload(int nDof, int nContrib, const int *slotOff, const int *blkOff,
                const int *msz, const int *gidx, const double *blk,
                const double *fact, const double *diag,
                const int *colorOf, int nColors);

    // Update only the values that changed (element blocks, factors, diagonal)
    // without re-allocating. The topology (slot/blk/msz/gidx layout) must be
    // identical to the last upload(); only the numeric arrays are copied. This
    // is the fast path for non-linear re-assembly where the connectivity is
    // unchanged. Returns false when the GPU path is unavailable or no problem
    // was previously uploaded.
    bool updateValues(const double *blk, const double *fact, const double *diag);

    // Copy the RHS to the device and reset the solution to zero.
    bool beginSolve(const double *b, int nDof);

    // Initialize the iteration: r = b, z = M^-1 r, rho = r . z, p = z.
    // Returns false on failure; rhoOut receives the initial r . z.
    bool pcgInit(double *rhoOut);

    // Advance one PCG iteration. rho is the previous r . z. On success returns
    // true and fills denom (= p . A p), rnorm (= ||r||_2) and rhoNew (= r . z).
    bool pcgStep(double rho, double *denom, double *rnorm, double *rhoNew);

    // Recompute the true residual ||b - A x||_2 (convergence guard).
    bool trueResidual(double *normOut);

    // Download the solution to the host.
    bool getSolution(double *x, int nDof);

    // Drop the device problem (called when the assembly is invalidated).
    void release();

    bool isAvailable() const { return available; }

private:
    bool ensureLoaded();
    void *lib;          // dlopen/LoadLibrary handle
    void *problem;      // opaque device problem owned by the DLL
    int nDof;
    int nContrib;
    bool available;     // DLL + device usable
    bool loadTried;     // do not retry a failed load every iteration
    bool uploaded;

    // Function pointers to the plain C ABI exported by the CUDA DLL. Kept as
    // raw addresses so the header does not depend on Windows headers.
    void *fnCreate;
    void *fnUpdateValues;
    void *fnBeginSolve;
    void *fnPcgInit;
    void *fnPcgStep;
    void *fnTrueResidual;
    void *fnGetSolution;
    void *fnDestroy;
    void *fnDeviceName;

    EBECudaAccelerator(const EBECudaAccelerator &);
    EBECudaAccelerator &operator=(const EBECudaAccelerator &);
};

#endif
