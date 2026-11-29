# Linear static check for the CSR sparse GPU-PCG system on a multi-DOF,
# multi-element 2D truss (18 elements, 8 nodes, 2 DOF per node). Compares
# the sparse GPU-PCG displacement field against the sparse direct solver
# UmfPack. With the CUDA DLL present this exercises the GPU path; otherwise
# it transparently falls back to the CPU PCG path (same expected result).

proc runStatic {systemType} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    set nid 0
    for {set j 0} {$j < 2} {incr j} {
        for {set i 0} {$i < 4} {incr i} {
            incr nid
            node $nid [expr {$i * 100.0}] [expr {$j * 100.0}]
        }
    }
    uniaxialMaterial Elastic 1 3000.0

    set ele 0
    for {set i 0} {$i < 3} {incr i} {
        set b  [expr {$i + 1}]
        set bn [expr {$i + 2}]
        set t  [expr {$i + 5}]
        set tn [expr {$i + 6}]
        incr ele; element truss $ele $b  $bn 2.0 1
        incr ele; element truss $ele $t  $tn 2.0 1
        incr ele; element truss $ele $b  $t  2.0 1
        incr ele; element truss $ele $bn $tn 2.0 1
        incr ele; element truss $ele $b  $tn 2.0 1
        incr ele; element truss $ele $t  $bn 2.0 1
    }

    fix 1 1 1
    fix 5 1 1

    pattern Plain 1 Linear {
        load 4 100.0 -50.0
        load 8 100.0 -50.0
    }
    constraints Plain
    numberer Plain
    system $systemType
    test NormUnbalance 1.0e-12 50
    algorithm Linear
    integrator LoadControl 1.0
    analysis Static
    if {[analyze 1] != 0} {
        puts stderr "$systemType static multi-DOF truss failed"
        exit 1
    }
    set result {}
    foreach nd {3 4 7 8} {
        lappend result [nodeDisp $nd 1] [nodeDisp $nd 2]
    }
    return $result
}

set gpu [runStatic sparsegpucg]
set direct [runStatic UmfPack]
puts "SPARSEGPU_STATIC_DISP=$gpu"
puts "UMFPACK_STATIC_DISP=$direct"
set maxErr 0.0
set nComp [llength $gpu]
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $gpu $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
}
puts "SPARSEGPU_STATIC_MAX_ERR=$maxErr"
if {$maxErr > 1.0e-8} {
    puts stderr "Sparse GPU-PCG static response mismatch vs UmfPack: maxErr=$maxErr"
    exit 1
}
set peak 0.0
foreach v $gpu { if {abs($v) > $peak} { set peak [expr {abs($v)}] } }
if {$peak < 1.0e-4} { puts stderr "Sparse GPU-PCG static: trivial solution"; exit 1 }
puts "SPARSEGPU_PCG_STATIC_PASSED"
exit
