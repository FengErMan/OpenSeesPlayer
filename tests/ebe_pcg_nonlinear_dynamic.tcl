# Nonlinear transient: EBE-PCG vs UmfPack on the same Newmark transient model
# of a multi-DOF 2D truss (18 elements, 9 nodes) with Steel01 members and
# nodal masses. Exercises the effective tangent (K + C + M contributions) fed
# into EBE-PCG by the integrator over multiple time steps.
proc runTransient {systemType} {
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
    # Nodal masses on the free edge.
    mass 4 1.0 1.0
    mass 8 1.0 1.0
    mass 3 0.5 0.5
    mass 7 0.5 0.5

    timeSeries Path 1 -dt 0.01 -values {0.0 100.0 250.0 400.0 250.0 0.0}
    pattern UniformExcitation 1 1 -accel 1
    constraints Plain
    numberer Plain
    system $systemType
    test NormUnbalance 1.0e-8 50
    algorithm Newton
    integrator Newmark 0.5 0.25
    analysis Transient
    set result {}
    for {set i 0} {$i < 5} {incr i} {
        if {[analyze 1 0.01] != 0} {
            puts stderr "$systemType nonlinear transient failed at step [expr {$i + 1}]"
            exit 1
        }
        lappend result [nodeDisp 4 1] [nodeDisp 4 2] [nodeDisp 8 1] [nodeDisp 8 2]
    }
    return $result
}

set ebe [runTransient ebepcg]
set direct [runTransient UmfPack]
set nComp [llength $ebe]
set maxErr 0.0
set peak 0.0
for {set i 0} {$i < $nComp} {incr i} {
    set d [expr {abs([lindex $ebe $i] - [lindex $direct $i])}]
    if {$d > $maxErr} { set maxErr $d }
    set a [expr {abs([lindex $ebe $i])}]
    if {$a > $peak} { set peak $a }
}
puts "EBE_DYNAMIC_MAX_ERR=$maxErr"
puts "EBE_DYNAMIC_PEAK_DISP=$peak"
if {$maxErr > 1.0e-7} {
    puts stderr "EBE-PCG transient response differs from UmfPack: maxErr=$maxErr"
    exit 1
}
if {$peak < 0.05} { puts stderr "dynamic case did not reach yielding"; exit 1 }
puts "EBE_PCG_NONLINEAR_DYNAMIC_PASSED"
exit
