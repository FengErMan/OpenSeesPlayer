# Multi-DOF 2D truss (18 elements, 10 nodes): verify EBE-PCG against UmfPack.
# This exercises the compact active-DOF mapping, the diagonal Jacobi
# preconditioner on shared DOFs, and the EBE matrix-vector product on
# non-trivial (2x2 local) stiffness blocks with constrained supports.
proc run2DTruss {systemType} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    # A 2D truss: bottom chord nodes along y=0, top chord nodes along y=80,
    # triangulated with diagonals so the system is SPD.
    #   top:    1    2    3    4    5     (x = 0,60,120,180,240)
    #   bottom: 6    7    8    9    10    (x = 0,60,120,180,240)
    set xs {0 60 120 180 240}
    for {set i 0} {$i < 5} {incr i} {
        node [expr {$i + 1}] [lindex $xs $i] 80.0
    }
    for {set i 0} {$i < 5} {incr i} {
        node [expr {$i + 6}] [lindex $xs $i] 0.0
    }
    uniaxialMaterial Elastic 1 3000.0
    set ele 0
    for {set i 0} {$i < 4} {incr i} {
        set t1 [expr {$i + 1}]
        set t2 [expr {$i + 2}]
        set b1 [expr {$i + 6}]
        set b2 [expr {$i + 7}]
        # top chord, bottom chord
        incr ele; element truss $ele $t1 $t2 5.0 1
        incr ele; element truss $ele $b1 $b2 5.0 1
        # vertical
        incr ele; element truss $ele $t1 $b1 5.0 1
        # diagonal (t1 -> b2)
        incr ele; element truss $ele $t1 $b2 3.0 1
        # diagonal (b1 -> t2)
        incr ele; element truss $ele $b1 $t2 3.0 1
    }
    # last vertical at the right end
    incr ele; element truss $ele 5 10 5.0 1
    # total = 4*5 + 1 = 21 elements

    # Fix left edge (nodes 1 and 6) fully.
    fix 1 1 1
    fix 6 1 1
    # Fix bottom chord vertical (roll supports) to stabilize out-of-plane DOFs.
    for {set i 7} {$i <= 10} {incr i} { fix $i 0 1 }

    pattern Plain 1 Linear {
        load 5 50.0 -20.0
        load 4 30.0 -10.0
        load 10 -20.0 -40.0
    }
    constraints Plain
    numberer Plain
    system $systemType
    test NormUnbalance 1.0e-12 100
    algorithm Linear
    integrator LoadControl 1.0
    analysis Static
    if {[analyze 1] != 0} {
        puts stderr "$systemType 2D truss failed"
        exit 1
    }
    set result {}
    foreach nd {2 3 4 5 7 8 9 10} {
        lappend result [nodeDisp $nd 1] [nodeDisp $nd 2]
    }
    return $result
}

set ebe [run2DTruss ebepcg]
set direct [run2DTruss UmfPack]
set nComp [llength $ebe]
set maxErr 0.0
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $ebe $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
}
set peak 0.0
foreach v $ebe { if {abs($v) > $peak} { set peak [expr {abs($v)}] } }
puts "EBE_2D_TRUSS_MAX_ERR=$maxErr"
puts "EBE_2D_TRUSS_PEAK_DISP=$peak"
if {$maxErr > 1.0e-8} {
    puts stderr "EBE-PCG 2D truss response mismatch vs UmfPack: maxErr=$maxErr"
    exit 1
}
if {$peak < 1.0e-5} { puts stderr "EBE-PCG 2D truss: trivial solution"; exit 1 }
puts "EBE_PCG_2D_TRUSS_PASSED"
exit
