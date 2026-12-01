# Synthesis + implementation + bitstream + the reports you need for the project write-up.
#   vivado -mode batch -source scripts/build_fpga.tcl
# NOT TESTED against a Vivado install by the author.
set script_dir [file dirname [file normalize [info script]]]
set root       [file normalize [file join $script_dir ..]]
set proj       [file join $root build vivado tinytpu.xpr]
set rep        [file join $root build reports]
file mkdir $rep

open_project $proj
reset_run synth_1
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
report_utilization    -file [file join $rep utilization.rpt]
report_timing_summary -file [file join $rep timing_summary.rpt]
report_power          -file [file join $rep power.rpt]
puts "Reports in $rep  (check WNS in timing_summary.rpt; the bitstream is in the impl_1 run folder)"
