# Pblocks for the lane kernel (hls/src/sagru_lanes.cpp, GPU run G2). Sourced in the implementation run before
# opt_design (create_bd.tcl, argument pre_opt_tcl).
#
# Device layout of the XCK26 (queried from a routed design, build/device_query.tcl): 13 DSP columns of 96 sites
# spread over the width, and a single URAM column of 64 sites at the right edge. Each lane needs 21 URAM and about
# 480 DSP. So the lanes are stacked: lane 0 in the lower half of the device (clock-region rows 0 and 1: URAM 0-31,
# 624 DSP sites), lane 1 in the upper half (rows 2 and 3). Each lane then has its part of the URAM column beside
# it and DSP columns across its whole width, and the two lanes meet only along the middle row boundary, where the
# splitter, the merger and the bus logic are free to sit.
#
# A lane = its frame-loop process (multipliers, pipeline, tables) + its state memory + its bank map + its copies of
# the weight memories (HLS keeps the memories at the kernel's top level; their instance names carry the lane index).
# If the frame loop or the state memory of a lane is not found by name, the script says so in the log and goes on.
proc lane_cells {l} {
  set pats [list "*lane_frame_${l}_U0" "*h_mem_l_${l}_U" "*bank_map_l_${l}_U" "*Wh_l_${l}_*_U" "*Wi_l_${l}_*_U" \
                 "*B_l_${l}_*_U" "*BHN_l_${l}_*_U" "*WO_l_${l}_*_U" "*BO_l_${l}_U"]
  set cells {}
  foreach p $pats {
    foreach c [get_cells -hierarchical -quiet -filter "IS_PRIMITIVE == 0 && NAME =~ $p"] { lappend cells $c }
  }
  return [lsort -unique $cells]
}
set ranges [list {CLOCKREGION_X0Y0:CLOCKREGION_X2Y1} {CLOCKREGION_X0Y2:CLOCKREGION_X2Y3}]
for {set l 0} {$l < 2} {incr l} {
  set cells [lane_cells $l]
  set nproc [llength [get_cells -hierarchical -quiet -filter "IS_PRIMITIVE == 0 && NAME =~ *lane_frame_${l}_U0"]]
  set nuram [llength [get_cells -hierarchical -quiet -filter "REF_NAME == URAM288 && NAME =~ *h_mem_l_${l}_U*"]]
  set ndsp [llength [get_cells -hierarchical -quiet -filter "REF_NAME == DSP48E2 && NAME =~ *lane_frame_${l}_U0*"]]
  puts "LANE $l: [llength $cells] hierarchical cells (frame-loop instances $nproc), URAM $nuram, DSP in the frame loop $ndsp"
  if {$nproc < 1 || $nuram < 1} {
    # not fatal: the build log says so and the run goes on without this Pblock (the result is then not a lane layout)
    puts "LANE $l: PBLOCK NOT MADE - the frame loop or the state memory was not found by name"
    continue
  }
  set pb [create_pblock pb_lane$l]
  resize_pblock $pb -add [lindex $ranges $l]
  add_cells_to_pblock $pb $cells
  puts "LANE $l: Pblock pb_lane$l = [lindex $ranges $l]"
}
