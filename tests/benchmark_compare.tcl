# Unified benchmark: EBE-PCG vs SparseGenGpu-PCG vs UmfPack (direct solver).
#
# Usage: OpenSees.exe benchmark_compare.tcl <solver> <nx> <ny> <nz> <tol> [maxIter]
#   solver : ebepcg | sparsegpucg | UmfPack
#   nx,ny,nz : elements per axis (nodes = (nx+1)*(ny+1)*(nz+1), DOF ~ 3*nodes)
#   tol : convergence tolerance (PCG); ignored by UmfPack
#   maxIter : max iterations (0 = default)
#
# Backend selection is via environment variables (set by the caller):
#   OPENSEES_EBE_CUDA=0      -> EBE-PCG CPU fallback
#   OPENSEES_SPARSEGPU_CUDA=0-> SparseGenGpu CPU fallback
#   (unset)                  -> GPU path
#
# The same 3D brick cube (ElasticIsotropic, one face fixed, opposite face
# loaded) is built for every solver so results are directly comparable.
# Only the analysis solve() phase is timed.

if {$argc < 5} {
    puts stderr "usage: benchmark_compare.tcl solver nx ny nz tol \[maxIter\]"
    exit 1
}

set solver [lindex $argv 0]
set nx     [lindex $argv 1]
set ny     [lindex $argv 2]
set nz     [lindex $argv 3]
set tol    1.0e-10
if {$argc >= 5} { set tol [lindex $argv 4] }
set maxIter 0
if {$argc >= 6} { set maxIter [lindex $argv 5] }

set nxp [expr {$nx + 1}]
set nyp [expr {$ny + 1}]
set nzp [expr {$nz + 1}]

# ---- Model (identical for all solvers) ----
wipe
model BasicBuilder -ndm 3 -ndf 3

set id 0
for {set k 0} {$k <= $nz} {incr k} {
    for {set j 0} {$j <= $ny} {incr j} {
        for {set i 0} {$i <= $nx} {incr i} {
            incr id
            node $id [expr {double($i)}] [expr {double($j)}] [expr {double($k)}]
        }
    }
}

set E 200000.0
nDMaterial ElasticIsotropic 1 $E 0.25 0.0

set ele 0
for {set k 0} {$k < $nz} {incr k} {
    for {set j 0} {$j < $ny} {incr j} {
        for {set i 0} {$i < $nx} {incr i} {
            set n1 [expr {$k * $nyp * $nxp + $j * $nxp + $i + 1}]
            set n2 [expr {$n1 + 1}]
            set n4 [expr {$n1 + $nxp}]
            set n3 [expr {$n4 + 1}]
            set n5 [expr {$n1 + $nyp * $nxp}]
            set n6 [expr {$n5 + 1}]
            set n8 [expr {$n5 + $nxp}]
            set n7 [expr {$n8 + 1}]
            incr ele
            element stdBrick $ele $n1 $n2 $n3 $n4 $n5 $n6 $n7 $n8 1
        }
    }
}

# Fix the k=0 face (z-min face), all 3 DOFs
for {set j 0} {$j <= $ny} {incr j} {
    for {set i 0} {$i <= $nx} {incr i} {
        fix [expr {$j * $nxp + $i + 1}] 1 1 1
    }
}

# Load the top face (+z), unit load in z
timeSeries Linear 1
pattern Plain 1 1 {
    for {set j 0} {$j <= $ny} {incr j} {
        for {set i 0} {$i <= $nx} {incr i} {
            set n [expr {$nzp * $nyp * $nxp - $nyp * $nxp + $j * $nxp + $i + 1}]
            load $n 0.0 0.0 1.0
        }
    }
}

constraints Plain
numberer Plain

# ---- Select solver ----
set sname $solver
if {$solver eq "ebepcg" || $solver eq "EBEPCG"} {
    system ebepcg $tol $maxIter
    set sname "ebepcg"
} elseif {$solver eq "sparsegpucg" || $solver eq "SparseGpuCG"} {
    system sparsegpucg $tol $maxIter
    set sname "sparsegpucg"
} elseif {$solver eq "UmfPack" || $solver eq "Umfpack" || $solver eq "umfpack"} {
    system UmfPack
    set sname "UmfPack"
} else {
    puts stderr "unknown solver: $solver"
    exit 1
}

test NormUnbalance 1.0e-8 200
algorithm Linear
integrator LoadControl 1.0
analysis Static

set t0 [clock milliseconds]
set ok [analyze 1]
set t1 [clock milliseconds]
set dt [expr {$t1 - $t0}]

# Reference displacement at a mid-span node (z-dir).
set mid [expr {($nzp / 2) * $nyp * $nxp + ($nyp / 2) * $nxp + ($nxp / 2) + 1}]
set disp [nodeDisp $mid 3]

puts "RESULT solver=$sname dof=[expr {3*$nxp*$nyp*$nzp}] ele=$ele ok=$ok time_ms=$dt disp=$disp"
