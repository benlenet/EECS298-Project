# Re-run implementation of an existing create_bd.tcl project with a stronger strategy (timing closure).
# usage: vivado -mode batch -source reimpl.tcl -tclargs <out_dir> [strategy=Performance_ExplorePostRoutePhysOpt] [jobs=6]
set out_dir  [lindex $argv 0]
set strategy [expr {[llength $argv] > 1 ? [lindex $argv 1] : "Performance_ExplorePostRoutePhysOpt"}]
set jobs     [expr {[llength $argv] > 2 ? [lindex $argv 2] : 6}]
open_project $out_dir/proj/spikgru_kv260.xpr
set_property strategy $strategy [get_runs impl_1]
reset_run impl_1
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "implementation failed: [get_property STATUS [get_runs impl_1]]" }
open_run impl_1
set tag [string map {_ ""} $strategy]
report_utilization -file $out_dir/utilization_$tag.rpt
report_timing_summary -file $out_dir/timing_summary_$tag.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "WNS $wns (strategy $strategy)"
set bit [glob $out_dir/proj/spikgru_kv260.runs/impl_1/*.bit]
file mkdir $out_dir/closed
file copy -force $bit $out_dir/closed/spikgru.bit
set bif [open $out_dir/closed/spikgru.bif w]
puts $bif "all:\n{\n  [file normalize $out_dir/closed/spikgru.bit]\n}"
close $bif
exec bootgen -arch zynqmp -image $out_dir/closed/spikgru.bif -process_bitstream bin -w on
puts "DONE $out_dir/closed/spikgru.bit(.bin), WNS $wns"
