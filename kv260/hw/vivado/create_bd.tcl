# KV260 system for the SA-GRU kernel (m_axi variant): Zynq UltraScale+ PS with the KV260 SOM preset, the HLS IP,
# s_axi_control on M_AXI_HPM0_FPD, the three m_axi ports through a SmartConnect to S_AXI_HP0_FPD, PL clock 0 at
# the HLS target. Writes the bitstream, a .bit.bin for the Linux FPGA manager, and the .xsa.
#
# usage: vivado -mode batch -source create_bd.tcl -tclargs <ip_repo> <out_dir> [mhz=250] [board_part] [jobs=8] [strategy] [irq=0] [gate=0] [pre_opt_tcl] [ip_cache_dir]
# ip_cache_dir: the <project>.cache/ip folder of an earlier build; pre_opt_tcl may be "none"
# strategy: implementation strategy of impl_1 (default: Vivado's default; Performance_ExplorePostRoutePhysOpt closed 250 MHz)
# irq = 1 (kernel v3): the kernel's interrupt output (ap_done, enabled through the IER / GIE registers) goes to
#   pl_ps_irq0[0] = GIC SPI 89; the overlay hw/overlay/sagru_v3.dtso exposes it as a UIO device.
# gate = 1 (kernel v4 with SG_V4_SERVE): hardware clock switch. Every PL clock load (kernel, SmartConnect, reset
#   block, the PS-side AXI port clocks) runs on a BUFGCE fed by pl_clk0; its enable comes from sg_clkgate.v and passes
#   every cycle while the kernel's want_fast output is 1, and one cycle in 25 otherwise. The clock never stops, so
#   an AXI access from the host always completes. The script checks the gate's wiring before it implements.
# pre_opt_tcl (lane kernel, G2): a Tcl file sourced in the implementation run before opt_design, e.g. hw/vivado/lanes_pblocks.tcl
#   (one Pblock per lane). It runs inside the implementation run, on the linked netlist.
# Interface widths stay at the PS defaults (128 bit), which match the AFI registers read on the board
# (FPD_SLCR AFI_FS = 0xa00, AFIFM*_RDCTRL/WRCTRL fabric width 128), so no AFI override is needed in the overlay.
set ip_repo   [lindex $argv 0]
set out_dir   [lindex $argv 1]
set mhz       [expr {[llength $argv] > 2 ? [lindex $argv 2] : 250}]
set board     [expr {[llength $argv] > 3 ? [lindex $argv 3] : "xilinx.com:kv260_som:part0:1.4"}]
set jobs      [expr {[llength $argv] > 4 ? [lindex $argv 4] : 8}]
set strategy  [expr {[llength $argv] > 5 ? [lindex $argv 5] : ""}]
set irq       [expr {[llength $argv] > 6 ? [lindex $argv 6] : 0}]
set gate      [expr {[llength $argv] > 7 ? [lindex $argv 7] : 0}]
set pre_opt   [expr {[llength $argv] > 8 ? [lindex $argv 8] : ""}]
if {$pre_opt eq "none"} { set pre_opt "" }
set ip_cache  [expr {[llength $argv] > 9 ? [lindex $argv 9] : ""}]
set here      [file dirname [file normalize [info script]]]
set part      xck26-sfvc784-2LV-c

file mkdir $out_dir
create_project sagru_kv260 $out_dir/proj -part $part -force
set_property board_part $board [current_project]
if {$ip_cache ne "" && [file isdirectory $ip_cache]} {
  # reuse the out-of-context synthesis results of an earlier build of the same IPs (saves about 15 minutes of a
  # time-boxed attempt); Vivado only takes an entry when the IP and its configuration are identical
  if {[catch {config_ip_cache -use_cache_location [file normalize $ip_cache]} msg]} { puts "IP cache: config_ip_cache said: $msg" }
  catch {set_property IP_OUTPUT_REPO [file normalize $ip_cache] [current_project]}
  puts "IP cache: [get_property IP_OUTPUT_REPO [current_project]] (mode [get_property IP_CACHE_PERMISSIONS [current_project]])"
}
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
if {$gate} {
  if {[llength [get_bd_pins -quiet sagru_0/want_fast]] == 0} { error "gate=1 needs a kernel built with SG_V4_SERVE (no want_fast port)" }
  add_files -norecurse [file join $here sg_clkgate.v]
  update_compile_order -fileset sources_1
  create_bd_cell -type module -reference sg_clkgate clkgate_0
  set cb [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf clkbuf_0]
  set_property -dict [list CONFIG.C_BUF_TYPE {BUFGCE}] $cb
  connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins clkbuf_0/BUFGCE_I] [get_bd_pins clkgate_0/clk]
  connect_bd_net [get_bd_pins clkgate_0/ce] [get_bd_pins clkbuf_0/BUFGCE_CE]
  connect_bd_net [get_bd_pins sagru_0/want_fast] [get_bd_pins clkgate_0/want_fast]
  set clk /clkbuf_0/BUFGCE_O
  puts "clock gate: pl_clk0 -> BUFGCE (enable from sg_clkgate, request from sagru_0/want_fast) -> $clk"
}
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
connect_bd_net [get_bd_pins $clk] [get_bd_pins $smc/aclk] [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk]
set rst [lindex [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] 0]
connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins $smc/aresetn]
puts "memory masters: [llength $masters] -> $smc -> S_AXI_HP0_FPD; reset from $rst"
# Every reset block must take the PS reset. With the clock gate, the automation creates a reset block for the
# buffer's output clock and leaves its ext_reset_in open. Vivado then ties the pin to 0 (critical warning BD 41-759),
# which for this active-low input means reset asserted for ever: the kernel and both SmartConnects never answer and
# the first register access from the host hangs the board. That is what G3 attempt 1 did on 2026-11-30.
foreach r [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] {
  if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins $r/ext_reset_in]]] == 0} {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins $r/ext_reset_in]
    puts "RESET $r: ext_reset_in was open -> connected to pl_resetn0"
  }
}
if {$irq} {
  set_property CONFIG.PSU__USE__IRQ0 {1} $ps
  connect_bd_net [get_bd_pins sagru_0/interrupt] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]
  puts "interrupt: sagru_0/interrupt -> pl_ps_irq0 (GIC SPI 89)"
}
assign_bd_address
validate_bd_design
save_bd_design
# Reset and clock wiring check, for every build (gate or not): no reset block may run without the PS reset, and no
# clock or reset input of any block may be left open (Vivado would tie it to 0 and only warn).
foreach r [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}] {
  set src [get_bd_pins -quiet -of_objects [get_bd_nets -quiet -of_objects [get_bd_pins $r/ext_reset_in]] -filter {DIR == O}]
  puts "RESET $r: ext_reset_in driven by '$src' (C_EXT_RESET_HIGH = [get_property CONFIG.C_EXT_RESET_HIGH $r])"
  if {$src ne "/zynq_ultra_ps_e_0/pl_resetn0"} { error "reset block $r: ext_reset_in is not driven by pl_resetn0" }
  if {[get_property CONFIG.C_EXT_RESET_HIGH $r] != 0} { error "reset block $r: ext_reset_in is not active low" }
}
set open_pins {}
foreach c [get_bd_cells] {
  foreach p [get_bd_pins -quiet -of_objects $c -filter {DIR == I && (TYPE == clk || TYPE == rst)}] {
    if {[llength [get_bd_nets -quiet -of_objects $p]] == 0} { lappend open_pins $p }
  }
}
puts "RESET/CLOCK open input pins: [llength $open_pins] $open_pins"
# Two optional inputs of a reset block may stay open: both have an inactive default, as the generated netlist of the
# board-verified builds shows (.aux_reset_in(1'b1), active low; .mb_debug_sys_rst(1'b0), active high). Anything else
# may not. (The first form of this check allowed aux_reset_in only and stopped the G3 rebuild after 30 s.)
foreach p $open_pins {
  if {![string match */aux_reset_in $p] && ![string match */mb_debug_sys_rst $p]} { error "open clock or reset input: $p" }
}
if {$gate} {
  # Wiring check before any implementation time is spent: the free clock must reach only the buffer and the enable
  # generator, the enable must come from the generator, and every other clock pin must be on the gated clock.
  set free [lsort [get_bd_pins -of_objects [get_bd_nets -of_objects [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]] -filter {DIR == I}]]
  set gated [lsort [get_bd_pins -of_objects [get_bd_nets -of_objects [get_bd_pins clkbuf_0/BUFGCE_O]] -filter {DIR == I}]]
  set cesrc [get_bd_pins -of_objects [get_bd_nets -of_objects [get_bd_pins clkbuf_0/BUFGCE_CE]] -filter {DIR == O}]
  puts "GATE free-clock loads: $free"
  puts "GATE gated-clock loads: $gated"
  puts "GATE enable driver: $cesrc"
  if {$free ne [lsort {/clkbuf_0/BUFGCE_I /clkgate_0/clk}]} { error "clock gate: unexpected loads on the free clock" }
  if {$cesrc ne "/clkgate_0/ce"} { error "clock gate: the enable is not driven by sg_clkgate" }
  foreach need {/sagru_0/ap_clk /zynq_ultra_ps_e_0/maxihpm0_fpd_aclk /zynq_ultra_ps_e_0/saxihp0_fpd_aclk /smc_mem/aclk} {
    if {[lsearch -exact $gated $need] < 0} { error "clock gate: $need is not on the gated clock" }
  }
  # the request crosses from the gated clock into the two-flop synchroniser of sg_clkgate
  set xf [open $out_dir/clkgate.xdc w]
  puts $xf {set_false_path -to [get_pins -hierarchical -filter {NAME =~ *clkgate_0*wf_reg[0]/D}]}
  close $xf
  add_files -fileset constrs_1 -norecurse $out_dir/clkgate.xdc
}
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]] {
  puts "ADDR [get_property NAME $s] offset [format 0x%X [get_property OFFSET $s]] range [format 0x%X [get_property RANGE $s]]"
}

set wrapper [make_wrapper -files [get_files sagru.bd] -top]
add_files -norecurse $wrapper
set_property top sagru_wrapper [current_fileset]
if {$strategy ne ""} { set_property strategy $strategy [get_runs impl_1] }
if {$pre_opt ne ""} {
  set_property STEPS.OPT_DESIGN.TCL.PRE [file normalize $pre_opt] [get_runs impl_1]
  puts "pre-opt hook: [file normalize $pre_opt]"
}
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
