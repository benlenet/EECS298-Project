# KV260 system for the SA-GRU kernel (m_axi variant): Zynq UltraScale+ PS with the KV260 SOM preset, the HLS IP,
# s_axi_control on M_AXI_HPM0_FPD, the three m_axi ports through a SmartConnect to S_AXI_HP0_FPD, PL clock 0 at
# the HLS target. Writes the bitstream, a .bit.bin for the Linux FPGA manager, and the .xsa.
#
# usage: vivado -mode batch -source create_bd.tcl -tclargs <ip_repo> <out_dir> [mhz=250] [board_part] [jobs=8] [strategy] [irq=0]
# strategy: implementation strategy of impl_1 (default: Vivado's default; Performance_ExplorePostRoutePhysOpt closed 250 MHz)
# irq = 1 (kernel v3): the kernel's interrupt output (ap_done, enabled through the IER / GIE registers) goes to
#   pl_ps_irq0[0] = GIC SPI 89; the overlay hw/overlay/sagru_v3.dtso exposes it as a UIO device.
# Interface widths stay at the PS defaults (128 bit), which match the AFI registers read on the board
# (FPD_SLCR AFI_FS = 0xa00, AFIFM*_RDCTRL/WRCTRL fabric width 128), so no AFI override is needed in the overlay.
set ip_repo   [lindex $argv 0]
set out_dir   [lindex $argv 1]
set mhz       [expr {[llength $argv] > 2 ? [lindex $argv 2] : 250}]
set board     [expr {[llength $argv] > 3 ? [lindex $argv 3] : "xilinx.com:kv260_som:part0:1.4"}]
set jobs      [expr {[llength $argv] > 4 ? [lindex $argv 4] : 8}]
set strategy  [expr {[llength $argv] > 5 ? [lindex $argv 5] : ""}]
set irq       [expr {[llength $argv] > 6 ? [lindex $argv 6] : 0}]
set part      xck26-sfvc784-2LV-c

file mkdir $out_dir
create_project sagru_kv260 $out_dir/proj -part $part -force
set_property board_part $board [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog
set vlnv [lindex [get_ipdefs -filter {NAME == sagru_top}] 0]
if {$vlnv eq ""} { error "sagru_top IP not found in $ip_repo" }
puts "HLS IP: $vlnv"

create_bd_design sagru
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} \
  CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz \
  CONFIG.PSU__FPGA_PL1_ENABLE {0} CONFIG.PSU__FPGA_PL2_ENABLE {0} CONFIG.PSU__FPGA_PL3_ENABLE {0} \
] $ps
puts "M_AXI_HPM0_FPD width: [get_property CONFIG.PSU__MAXIGP0__DATA_WIDTH $ps], S_AXI_HP0_FPD width: [get_property CONFIG.PSU__SAXIGP2__DATA_WIDTH $ps]"
puts "PL0 actual MHz: [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps]"

set k [create_bd_cell -type ip -vlnv $vlnv sagru_0]
set clk /zynq_ultra_ps_e_0/pl_clk0
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
  -config [list Clk_master $clk Clk_slave $clk Clk_xbar $clk Master /zynq_ultra_ps_e_0/M_AXI_HPM0_FPD Slave /sagru_0/s_axi_control intc_ip "New AXI SmartConnect" master_apm 0] \
  [get_bd_intf_pins sagru_0/s_axi_control]
# memory side, wired explicitly: one SmartConnect with a slave port per kernel master, to S_AXI_HP0_FPD
set masters [get_bd_intf_pins -of_objects $k -filter {MODE == Master}]
set smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect smc_mem]
set_property -dict [list CONFIG.NUM_SI [llength $masters] CONFIG.NUM_MI 1] $smc
set i 0
foreach m $masters {
  connect_bd_intf_net $m [get_bd_intf_pins $smc/[format S%02d_AXI $i]]
  incr i
}
connect_bd_intf_net [get_bd_intf_pins $smc/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins $smc/aclk] [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk]
set rst [lindex [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] 0]
connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins $smc/aresetn]
puts "memory masters: [llength $masters] -> $smc -> S_AXI_HP0_FPD; reset from $rst"
if {$irq} {
  set_property CONFIG.PSU__USE__IRQ0 {1} $ps
  connect_bd_net [get_bd_pins sagru_0/interrupt] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]
  puts "interrupt: sagru_0/interrupt -> pl_ps_irq0 (GIC SPI 89)"
}
assign_bd_address
validate_bd_design
save_bd_design
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]] {
  puts "ADDR [get_property NAME $s] offset [format 0x%X [get_property OFFSET $s]] range [format 0x%X [get_property RANGE $s]]"
}

set wrapper [make_wrapper -files [get_files sagru.bd] -top]
add_files -norecurse $wrapper
set_property top sagru_wrapper [current_fileset]
if {$strategy ne ""} { set_property strategy $strategy [get_runs impl_1] }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "implementation failed: [get_property STATUS [get_runs impl_1]]" }
open_run impl_1
report_utilization -file $out_dir/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file $out_dir/utilization_hier.rpt
report_timing_summary -file $out_dir/timing_summary.rpt
# for the record (overnight run O5.3): congestion, the ten worst setup paths, estimated power
catch {report_design_analysis -congestion -file $out_dir/congestion.rpt}
catch {report_timing -setup -max_paths 10 -nworst 1 -file $out_dir/critical_paths.rpt}
catch {report_power -file $out_dir/power_estimate.rpt}
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "WNS $wns"
set bit [glob $out_dir/proj/sagru_kv260.runs/impl_1/*.bit]
file copy -force $bit $out_dir/sagru.bit
write_hw_platform -fixed -include_bit -force $out_dir/sagru.xsa
# .bit.bin for fpgautil / xmutil
set bif [open $out_dir/sagru.bif w]
puts $bif "all:\n{\n  [file normalize $out_dir/sagru.bit]\n}"
close $bif
exec bootgen -arch zynqmp -image $out_dir/sagru.bif -process_bitstream bin -w on -o $out_dir/sagru.bit.bin
puts "DONE bitstream $out_dir/sagru.bit and .bit.bin, WNS $wns"
