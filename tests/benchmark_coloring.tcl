# EBE-PCG GPU vs CPU benchmark (post graph-coloring).
# Usage: OpenSees <this> <nx> <ny> <nz> <nSteps>
#   OPENSEES_EBE_CUDA=0  forces the serial CPU path.

proc buildBrick {nx ny nz} {
    wipe
    model BasicBuilder -ndm 3 -ndf 3
    set nxp [expr {$nx + 1}]
    set nyp [expr {$ny + 1}]
    set nzp [expr {$nz + 1}]
    set id 0
    for {set k 0} {$k <= $nz} {incr k} {
        for {set j 0} {$j <= $ny} {incr j} {
            for {set i 0} {$i <= $nx} {incr i} {
                incr id
                node $id [expr {$i * 1.0}] [expr {$j * 1.0}] [expr {$k * 1.0}]
            }
        }
    }
    set E 200000.0
    set nu 0.25
    nDMaterial ElasticIsotropic 1 $E $nu 0.0
    set ele 0
    for {set k 0} {$k < $nz} {incr k} {
        for {set j 0} {$j < $ny} {incr j} {
            for {set i 0} {$i < $nx} {incr i} {
                set n1 [expr {$k * $nxp * $nyp + $j * $nxp + $i + 1}]
                set n2 [expr {$n1 + 1}]
                set n4 [expr {$n1 + $nxp + 1}]
                set n3 [expr {$n1 + $nxp}]
                set n5 [expr {$n1 + $nxp * $nyp}]
                set n6 [expr {$n5 + 1}]
                set n8 [expr {$n5 + $nxp + 1}]
                set n7 [expr {$n5 + $nxp}]
                incr ele
                element stdBrick $ele $n1 $n2 $n4 $n3 $n5 $n6 $n8 $n7 1
            }
        }
    }
    for {set k 0} {$k <= $nz} {incr k} {
        for {set j 0} {$j <= $ny} {incr j} {
            fix [expr {$k * $nxp * $nyp + $j * $nxp + 1}] 1 1 1
        }
    }
    timeSeries Linear 1
    pattern Plain 1 1 {
        for {set k 0} {$k <= $nz} {incr k} {
            for {set j 0} {$j <= $ny} {incr j} {
                set n [expr {$k * $nxp * $nyp + $j * $nxp + $nx + 1}]
                load $n 1.0 0.0 0.0
            }
        }
    }
    return [expr {3 * $nxp * $nyp * $nzp}]
}

if {$argc < 3} { puts stderr "usage: <nx> <ny> <nz> <nSteps>"; exit 1 }
set nx [lindex $argv 0]
set ny [lindex $argv 1]
set nz [lindex $argv 2]
set nSteps 1
if {$argc >= 4} { set nSteps [lindex $argv 3] }
set tol 1.0e-10

set dof [buildBrick $nx $ny $nz]
constraints Plain
numberer Plain
system ebepcg $tol 0
test NormUnbalance $tol 5000
algorithm Linear
integrator LoadControl 1.0
analysis Static
set t0 [clock microseconds]
set ok 0
for {set s 0} {$s < $nSteps} {incr s} {
    if {[analyze 1] != 0} { set ok -1; break }
    incr ok
}
set t1 [clock microseconds]
set dt [expr {($t1 - $t0) / 1000.0}]
set nxp [expr {$nx + 1}]
set nyp [expr {$ny + 1}]
set mid [expr {$nxp * $nyp * ($nz / 2) + ($ny / 2) * $nxp + $nx + 1}]
set disp [nodeDisp $mid 1]
puts [format "RESULT dof=%d ok=%d time_ms=%.2f disp=%.8e" $dof $ok $dt $disp]
exit
