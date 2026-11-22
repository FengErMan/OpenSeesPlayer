# Nonlinear static: EBE-PCG vs UmfPack over a yielding Steel01 load path on a
# multi-DOF, multi-element 2D truss (18 elements, 9 nodes). Several members
# yield as the load increases, exercising the Newton + EBE-PCG loop through
# non-trivial (and locally non-SPD after yielding) tangent matrices.
proc runStaticPath {systemType} {
    wipe
    model BasicBuilder -ndm 2 -ndf 2
    set nid 0
    for {set j 0} {$j < 2} {incr j} {
        for {set i 0} {$i < 4} {incr i} {
            incr nid
            node $nid [expr {$i * 100.0}] [expr {$j * 100.0}]
        }
    }
    uniaxialMaterial Steel01 1 50.0 1000.0 0.02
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
    # total elements = 6 * 3 = 18
    fix 1 1 1
    fix 5 1 1
    # Increase load enough to drive members into yielding (Steel01 Fy=50,
    # area=2 -> yield force ~100 per member). Load 200 with 10 LoadControl
    # steps of 0.1 yields a stable progressive-yield path.
    pattern Plain 1 Linear {
        load 4 200.0 -100.0
    }
    constraints Plain
    numberer Plain
    system $systemType
    test NormUnbalance 1.0e-8 50
    algorithm Newton
    integrator LoadControl 0.1
    analysis Static
    for {set i 0} {$i < 10} {incr i} {
        if {[analyze 1] != 0} {
            puts stderr "$systemType nonlinear static failed at step [expr {$i + 1}]"
            exit 1
        }
    }
    set result {}
    foreach nd {3 4 7 8} {
        lappend result [nodeDisp $nd 1] [nodeDisp $nd 2]
    }
    return $result
}

set ebe [runStaticPath ebepcg]
set direct [runStaticPath UmfPack]
set nComp [llength $ebe]
set maxErr 0.0
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $ebe $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
}
set peak 0.0
foreach v $ebe { if {abs($v) > $peak} { set peak [expr {abs($v)}] } }
puts "EBE_STATIC_NONLINEAR_MAX_ERR=$maxErr"
puts "EBE_STATIC_NONLINEAR_PEAK_DISP=$peak"
if {$maxErr > 1.0e-8} {
    puts stderr "EBE-PCG nonlinear static response mismatch: maxErr=$maxErr"
    exit 1
}
if {$peak < 0.05} { puts stderr "nonlinear static did not reach yielding"; exit 1 }
puts "EBE_PCG_NONLINEAR_STATIC_PASSED"
exit
