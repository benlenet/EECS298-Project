# Run with Vivado 2026.2 and pass a project directory and unpacked HLS IP.
if {$argc != 2} {
    error "Usage: vivado -mode batch -source recreate_project.tcl -tclargs <project_dir> <ip_repo>"
}

set project_dir [file normalize [lindex $argv 0]]
set ip_repo [file normalize [lindex $argv 1]]
if {![file isfile [file join $ip_repo component.xml]]} {
    error "Expected the unpacked HLS IP repository at $ip_repo"
}

set script_dir [file dirname [file normalize [info script]]]
set board_part xilinx.com:kv260_som:part0:2.0
create_project cnn_gru_kv260 $project_dir -part xck26-sfvc784-2LV-c
set_property board_part $board_part [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

source [file join $script_dir create_bd.tcl]
cr_bd_cnn_gru_bd ""
set bd [get_files cnn_gru_bd.bd]
if {[llength $bd] != 1} {
    error "Vivado did not create the expected cnn_gru_bd block design"
}
add_files -norecurse [make_wrapper -files $bd -top]
set_property top cnn_gru_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1
close_project
puts "Created [file join $project_dir cnn_gru_kv260.xpr]"
