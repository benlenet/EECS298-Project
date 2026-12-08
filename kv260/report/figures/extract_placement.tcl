# Placement of a routed design, for the fabric figures (report/figures/build_figures.py).
# Opens the checkpoint read-only and writes four text files; extract_placement.py turns them into one small JSON.
#   vivado -mode batch -nojournal -nolog -source extract_placement.tcl -tclargs <routed .dcp> <out_dir>
set dcp [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
open_checkpoint $dcp

# every logic, DSP and memory site of the device, with its position on the placement grid
set ss [get_sites -filter {SITE_TYPE =~ SLICE* || SITE_TYPE == DSP48E2 || SITE_TYPE == URAM288 || SITE_TYPE =~ RAMB* || SITE_TYPE == PS8}]
set f [open $out/sites.csv w]
foreach n [get_property NAME $ss] t [get_property SITE_TYPE $ss] x [get_property RPM_X $ss] y [get_property RPM_Y $ss] u [get_property IS_USED $ss] {
  puts $f "$n,$t,$x,$y,$u"
}
close $f
puts "sites: [llength $ss]"

# every placed cell: site, primitive, hierarchical name
set cs [get_cells -hierarchical -filter {IS_PRIMITIVE == 1 && PRIMITIVE_LEVEL != INTERNAL}]
set f [open $out/cells.csv w]
set k 0
foreach n [get_property NAME $cs] r [get_property REF_NAME $cs] l [get_property LOC $cs] {
  if {$l ne ""} { puts $f "$l,$r,$n"; incr k }
}
close $f
puts "cells: [llength $cs], placed: $k"

# DSP blocks whose PCIN comes from another DSP block: the dedicated cascade links in use
set f [open $out/cascade.csv w]
set k 0
foreach c [get_cells -hierarchical -filter {REF_NAME == DSP48E2}] {
  set n [get_nets -quiet -of_objects [get_pins -quiet $c/PCIN[0]]]
  if {[llength $n] == 0} { continue }
  set drv [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == OUT}]
  if {[llength $drv] == 0} { continue }
  set dc [get_cells -quiet -of_objects $drv]
  if {![string match "DSP*" [get_property -quiet REF_NAME $dc]]} { continue }
  puts $f "[get_property LOC $c],[get_property LOC $dc]"
  incr k
}
close $f
puts "cascade links: $k"

set f [open $out/pblocks.txt w]
foreach pb [get_pblocks -quiet] { puts $f "[get_property NAME $pb];[get_property GRID_RANGES $pb]" }
close $f
puts "DONE placement"
