# EBE-PCG multi-element correctness: a 2D chain of many truss elements where
# interior free nodes are shared by two elements each (exercise scatter-add
# overlap in formAp and the diagonal Jacobi preconditioner on shared DOFs).
# 16 elements, 17 nodes, 2 DOF per node. Compare against UmfPack.
proc runChain {systemType} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    set nNode 17
    for {set i 1} {$i <= $nNode} {incr i} {
        node $i [expr {($i - 1) * 10.0}] 0.0
    }
    uniaxialMaterial Elastic 1 1000.0
    # Fully fix the left end (node 1), and fix y of all other nodes so the
    # horizontal chain has no rigid-body mode and the system is SPD.
    fix 1 1 1
    for {set i 2} {$i <= $nNode} {incr i} {
        fix $i 0 1
    }
    for {set i 1} {$i < $nNode} {incr i} {
        element truss $i $i [expr {$i + 1}] 1.0 1
    }
    # Load the free end in x.
    pattern Plain 1 Linear { load $nNode 10.0 0.0 }
    constraints Plain
    numberer Plain
    system $systemType
    test NormUnbalance 1.0e-12 50
    algorithm Linear
    integrator LoadControl 1.0
    analysis Static
    if {[analyze 1] != 0} {
        puts stderr "$systemType multi-element chain failed"
        exit 1
    }
    set result {}
    for {set i 2} {$i <= $nNode} {incr i} {
        lappend result [nodeDisp $i 1]
    }
    return $result
}

set ebe [runChain ebepcg]
set direct [runChain UmfPack]
set nComp [llength $ebe]
set maxErr 0.0
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $ebe $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
}
puts "EBE_CHAIN_DISP_LAST=[lindex $ebe end]"
puts "UMFPACK_CHAIN_DISP_LAST=[lindex $direct end]"
puts "EBE_CHAIN_MAX_ERR=$maxErr"
# Analytical: serial springs, each stiffness EA/L = 1000*1/10 = 100, 16 in
# series -> equivalent k = 100/16 = 6.25, displacement at free end = 10/6.25 = 1.6.
set expected 1.6
if {abs($maxErr) > 1.0e-10 || abs([lindex $ebe end] - $expected) > 1.0e-8} {
    puts stderr "EBE-PCG multi-element response mismatch (maxErr=$maxErr)"
    exit 1
}
puts "EBE_PCG_MULTIELEMENT_PASSED"
exit
