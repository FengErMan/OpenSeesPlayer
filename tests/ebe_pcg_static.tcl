# Linear static check for the matrix-free EBE-PCG system on a multi-DOF,
# multi-element 2D truss (12 elements, 9 nodes, 2 DOF per node). Compares
# the EBE-PCG displacement field against the sparse direct solver UmfPack.
proc runStatic {systemType} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    # Nodes of a 4x2 panel truss (grid of 3 x 2 nodes).
    # x coordinates: 0, 100, 200, 300 ; y coordinates: 0, 100
    set nid 0
    for {set j 0} {$j < 2} {incr j} {
        for {set i 0} {$i < 4} {incr i} {
            incr nid
            node $nid [expr {$i * 100.0}] [expr {$j * 100.0}]
        }
    }
    # nid mapping: row j=0 -> nodes 1,2,3,4 ; row j=1 -> nodes 5,6,7,8
    uniaxialMaterial Elastic 1 3000.0

    # Build a triangulated truss with full cross-bracing so the assembled
    # system is SPD (no mechanism). Each cell has: bottom chord, top chord,
    # two verticals, and two diagonals (6 bars per cell).
    set ele 0
    for {set i 0} {$i < 3} {incr i} {
        set b  [expr {$i + 1}]        ; # bottom-left
        set bn [expr {$i + 2}]        ; # bottom-right
        set t  [expr {$i + 5}]        ; # top-left
        set tn [expr {$i + 6}]        ; # top-right
        incr ele; element truss $ele $b  $bn 2.0 1
        incr ele; element truss $ele $t  $tn 2.0 1
        incr ele; element truss $ele $b  $t  2.0 1
        incr ele; element truss $ele $bn $tn 2.0 1
        incr ele; element truss $ele $b  $tn 2.0 1
        incr ele; element truss $ele $t  $bn 2.0 1
    }
    # total elements = 6 * 3 = 18

    # Fix the left edge (nodes 1 and 5) fully.
    fix 1 1 1
    fix 5 1 1

    # Apply loads at the free right-edge nodes.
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

set ebe [runStatic ebepcg]
set direct [runStatic UmfPack]
puts "EBE_STATIC_DISP=$ebe"
puts "UMFPACK_STATIC_DISP=$direct"
# Compare every component against the direct solver.
set maxErr 0.0
set nComp [llength $ebe]
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $ebe $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
}
puts "EBE_STATIC_MAX_ERR=$maxErr"
if {$maxErr > 1.0e-8} {
    puts stderr "EBE-PCG static response mismatch vs UmfPack: maxErr=$maxErr"
    exit 1
}
# Ensure the solution is non-trivial (not all zero).
set peak 0.0
foreach v $ebe { if {abs($v) > $peak} { set peak [expr {abs($v)}] } }
if {$peak < 1.0e-4} { puts stderr "EBE-PCG static: trivial solution"; exit 1 }
puts "EBE_PCG_STATIC_PASSED"
exit
