# Benchmark: sparse CSR GPU-PCG solve time on a 3D brick cube.
# Usage: OpenSees.exe benchmark_spgpu_scale.tcl <nx> <ny> <nz> <tol>
#   nx,ny,nz : number of elements per axis (nodes = (nx+1)*(ny+1)*(nz+1))
#   tol      : convergence tolerance (default 1e-10)
#
# The script measures the time spent inside the analysis solve() call.
# Run twice: once with default env (GPU path) and once with
# OPENSEES_SPARSEGPU_CUDA=0 (CPU fallback path) to compare.

if {$argc < 3} {
    puts stderr "usage: benchmark_spgpu_scale.tcl nx ny nz \[tol\]"
    exit 1
}
set nx [lindex $argv 0]
set ny [lindex $argv 1]
set nz [lindex $argv 2]
set tol 1.0e-10
if {$argc >= 4} { set tol [lindex $argv 3] }

set nxp [expr {$nx + 1}]
set nyp [expr {$ny + 1}]
set nzp [expr {$nz + 1}]

wipe
model BasicBuilder -ndm 3 -ndf 3

# Nodes
for {set k 0} {$k < $nzp} {incr k} {
    for {set j 0} {$j < $nyp} {incr j} {
        for {set i 0} {$i < $nxp} {incr i} {
            set id [expr {$k * $nyp * $nxp + $j * $nxp + $i + 1}]
            node $id [expr {double($i)}] [expr {double($j)}] [expr {double($k)}]
        }
    }
}

set E 200000.0
nDMaterial ElasticIsotropic 1 $E 0.25 0.0

# stdBrick elements (8-node, node ordering for OpenSees)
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

# Fix the k=0 face
for {set j 0} {$j < $nyp} {incr j} {
    for {set i 0} {$i < $nxp} {incr i} {
        set id [expr {$j * $nxp + $i + 1}]
        fix $id 1 1 1
    }
}

# Load the top face (+z)
timeSeries Linear 1
pattern Plain 1 1 {
    for {set j 0} {$j < $nyp} {incr j} {
        for {set i 0} {$i < $nxp} {incr i} {
            set id [expr {($nzp - 1) * $nyp * $nxp + $j * $nxp + $i + 1}]
            load $id 0.0 0.0 1.0
        }
    }
}

constraints Plain
numberer Plain
system sparsegpucg $tol 0
test NormUnbalance 1.0e-8 100
algorithm Linear
integrator LoadControl 1.0
analysis Static

set t0 [clock milliseconds]
set ok [analyze 1]
set t1 [clock milliseconds]
set dt [expr {$t1 - $t0}]

set mid [expr {($nzp / 2) * $nyp * $nxp + ($nyp / 2) * $nxp + ($nxp / 2) + 1}]
set disp [nodeDisp $mid 3]

puts "RESULT ok=$ok time_ms=$dt disp=$disp neq=$ele"
