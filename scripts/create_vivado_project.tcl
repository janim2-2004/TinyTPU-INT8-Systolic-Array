# Creates the Vivado project from the repository layout.
#   vivado -mode batch -source scripts/create_vivado_project.tcl
# or, in the Vivado Tcl console:  source scripts/create_vivado_project.tcl
# NOT TESTED against a Vivado install by the author: read the console output on first run.

set script_dir [file dirname [file normalize [info script]]]
set root       [file normalize [file join $script_dir ..]]
set proj_name  tinytpu
set proj_dir   [file join $root build vivado]
set part       xc7a35tcpg236-1     ;# Basys 3
set top_rtl    tinytpu_top         ;# change if your synthesis top has another name
set top_sim    tb_top              ;# your UVM testbench top
set golden_dir [file join $root golden]

proc find_files {dir patterns} {
    set found {}
    foreach f [glob -nocomplain -directory $dir -types f {*}$patterns] { lappend found $f }
    foreach d [glob -nocomplain -directory $dir -types d *] {
        set found [concat $found [find_files $d $patterns]]
    }
    return $found
}

create_project $proj_name $proj_dir -part $part -force

set rtl [find_files [file join $root rtl] {*.sv *.v *.svh *.vh}]
if {[llength $rtl] > 0} { add_files -norecurse -fileset sources_1 $rtl }

set tb [find_files [file join $root tb] {*.sv *.v *.svh}]
if {[llength $tb] > 0} { add_files -norecurse -fileset sim_1 $tb }

set xdc [glob -nocomplain -directory [file join $root constraints] *.xdc]
if {[llength $xdc] > 0} { add_files -norecurse -fileset constrs_1 $xdc }

# UVM 1.2 ships with the Vivado simulator; it is enabled with -L uvm.
set_property -name {xsim.compile.xvlog.more_options}   -value {-L uvm} -objects [get_filesets sim_1]
set_property -name {xsim.elaborate.xelab.more_options} -value {-L uvm} -objects [get_filesets sim_1]
# Tell testbenches where the golden files live:  $value$plusargs("GOLDEN_DIR=%s", dir)
set_property -name {xsim.simulate.xsim.more_options} -value "-testplusarg GOLDEN_DIR=$golden_dir" -objects [get_filesets sim_1]

if {[llength $rtl] > 0} { set_property top $top_rtl [get_filesets sources_1] }
if {[llength $tb]  > 0} { set_property top $top_sim [get_filesets sim_1] }
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "Project created in $proj_dir  (rtl files: [llength $rtl], tb files: [llength $tb], xdc: [llength $xdc])"
