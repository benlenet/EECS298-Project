"""Mutation test for the kernel testbench: each mutant must FAIL the bit-exact C-sim on the board.
A surviving mutant means the golden vectors or the testbench cannot see that kind of bug.

Kernel under test: hls/src/sagru_kernel.h + sagru_core.h through sagru_top.cpp, with hls/tb/tb_top.cpp.
usage: python hls/scripts/board_mutants.py [--tag h16d8relu_w12h12] [--jobs 3] [--local] [--config v2|a|b|s]
Writes results/csim_mutants.csv and results/logs/csim_mutants.log (config v2), or csim_mutants_v3<a|b>.* for the
kernel v3 configurations (overnight run O2; --local only):
  v2  no v3 flag, tag h16d8relu_w12h12
  a   SG_V3_OFFSET SG_V3_WIDEMAP, 8 banks, tag h16d8relu_w12h12_v3 (testbench cfg 0-3)
  b   a + SG_V3_ENS (testbench cfg 0-5)
  s   a + SG_BUILD_ID SG_V4_SERVE SG_V4_READOUT (GPU run; testbench cfg 0-3, 6, 7) -> csim_mutants_v3s.*
  d   s + SG_V4_DDR (GPU run G3c; testbench cfg 0-3, 6, 7, 8) -> csim_mutants_v3d.*
  l   the lane kernel hls/src/sagru_lanes.cpp (GPU run G2; testbench cfg 0-3) -> csim_mutants_v3l.*
A mutant carries the set of configurations whose compiled code contains its pattern (default: all three).
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote  # noqa: E402
from board_csim import stage  # noqa: E402

# (name, file, old, new, what it models). Every occurrence of `old` is replaced.
MUTANTS = [
    # command layer (sagru_top.cpp)
    ("bankmap_ignored", "src/sagru_kernel.h", "bank = bank_map[addr];", "bank = 0;", "per-neuron bank select lost (L0)"),
    ("bankmap_not_written", "src/sagru_kernel.h", "bank_map[n_start + n] = nmap[n].range(SG_BANKBITS - 1, 0);", "(void)nmap[n];", "SET_BANKMAP has no effect", "v2"),
    ("reset_ignored", "src/sagru_kernel.h", "if (nmap[n][7]) h_mem[n_start + n] = 0;", "(void)nmap[n];", "RESET_STATE has no effect", "v2"),
    ("reset_wrong_bit", "src/sagru_kernel.h", "if (nmap[n][7]) h_mem[n_start + n] = 0;", "if (nmap[n][0]) h_mem[n_start + n] = 0;", "RESET_STATE reads the wrong flag", "v2"),
    ("bankmap_not_written", "src/sagru_kernel.h", "bank_map[addr] = m.range(SG_BANKBITS - 1, 0);", "(void)m;", "SET_BANKMAP has no effect", "ab"),
    ("reset_ignored", "src/sagru_kernel.h", "if (m[7]) h_mem[addr] = 0;", "(void)m;", "RESET_STATE has no effect", "ab"),
    ("reset_wrong_bit", "src/sagru_kernel.h", "if (m[7]) h_mem[addr] = 0;", "if (m[0]) h_mem[addr] = 0;", "RESET_STATE reads the wrong flag", "ab"),
    ("load_wrong_bank", "src/sagru_kernel.h", "load_bank(payload, arg);", "load_bank(payload, 0);", "LOAD_BANK writes bank 0 (shadow bank overwrites live one)"),
    ("load_wh_bank0", "src/sagru_kernel.h", "Wh_m[g][k * SG_H + j] = (sg::w_t)payload[p++];", "Wh_m[g][j] = (sg::w_t)payload[p++];", "W_hh of every bank loaded into bank 0's columns"),
    ("load_skips_bias", "src/sagru_kernel.h", "    B_m[k][i] = (sg::b_t)payload[p++];", "    p++;", "LOAD_BANK drops the gate biases"),
    ("load_bo_missing", "src/sagru_kernel.h", "BO_m[k] = (sg::b_t)payload[p];", "(void)p;", "LOAD_BANK drops the readout bias"),
    ("last_column_dropped", "src/sagru_kernel.h", "if (col < SG_H) p +=", "if (col < SG_H - 1) p +=", "off-by-one in the column loop"),
    ("acc_not_reset", "src/sagru_kernel.h", "(c == 0) ? (sg::acc_t)0 : acc[g]", "acc[g]", "running sum not cleared at a new neuron"),
    ("state_not_written", "src/sagru_kernel.h", "h_mem[addr] = pack(h_new);", "h_mem[addr] = pack(h_cur);", "state write-back lost"),
    ("status_not_counted", "src/sagru_kernel.h", "++frames_run;", "", "status register not updated"),
    # memory interface (sagru_top.cpp: 128-bit words, burst reader and writer)
    ("y_padding_stale", "src/sagru_top.cpp", "sg_word_t a = (l == 0) ? (sg_word_t)0 : acc;", "sg_word_t a = acc;", "y lanes past neuron n-1 carry stale data"),
    ("y_extra_word", "src/sagru_top.cpp", "y[w] = ys.read();", "y[w] = ys.read();\n    if (w == (ny + 7) / 8 - 1) y[w + 1] = 0;", "writer writes past ceil(n/8) words"),
    ("x_lane_swap", "src/sagru_top.cpp", "(cur >> (16 * (n & 7)))", "(cur >> (16 * ((n & 7) ^ 1)))", "x lanes read in the wrong order"),
    # kernel v3, variant A: start offset, wide map port, eight banks
    ("offset_ignored_run", "src/sagru_kernel.h", "  int addr = n_start;\n#ifdef SG_V3_ENS\n  const bool ens", "  int addr = 0;\n#ifdef SG_V3_ENS\n  const bool ens", "RUN_FRAME ignores the start offset", "ab"),
    ("offset_ignored_map", "src/sagru_kernel.h", "  sg_nmap_t cur = 0;\n  int addr = n_start;", "  sg_nmap_t cur = 0;\n  int addr = 0;", "SET_BANKMAP / RESET_STATE ignore the start offset", "ab"),
    ("offset_not_advanced", "src/sagru_kernel.h", "      ++n;\n      ++addr;\n      c = 0;", "      ++n;\n      c = 0;", "state address stuck at the first neuron of the call", "ab"),
    ("bank_bit2_dropped", "src/sagru_kernel.h", "bank_map[addr] = m.range(SG_BANKBITS - 1, 0);", "bank_map[addr] = m.range(1, 0);", "bank map keeps only two bits (banks 4-7 alias 0-3)", "ab"),
    ("bank_wh_alias", "src/sagru_kernel.h", "Wh_m[g][bank * SG_H + col]", "Wh_m[g][(bank & 3) * SG_H + col]", "recurrent weights of banks 4-7 read from banks 0-3", "ab"),
    ("map_lane_order", "src/sagru_kernel.h", "(cur >> (8 * (n & 15)))", "(cur >> (8 * ((n & 15) ^ 1)))", "map bytes read in the wrong lane order", "ab"),
    ("map_word_period", "src/sagru_kernel.h", "if ((n & 15) == 0) cur = ms.read();", "if ((n & 31) == 0) cur = ms.read();", "map word advanced every 32 neurons", "ab"),
    # kernel v3, variant B: ensemble forwarding and on-chip combine
    ("ens_x_slot_index", "src/sagru_kernel.h", "xv = sg_read(in, ens ? r : n);", "xv = sg_read(in, n);", "forwarded input indexed by slot instead of ROI", "b"),
    ("ens_align_j0", "src/sagru_kernel.h", "(ap_uint<18>)hist.range(63, 48) + (ap_uint<18>)hist.range(95, 80)", "(ap_uint<18>)hist.range(47, 32) + (ap_uint<18>)hist.range(95, 80)", "combine uses y_d2 of t-3", "b"),
    ("ens_align_j1", "src/sagru_kernel.h", "(ap_uint<18>)hist.range(63, 48) + (ap_uint<18>)hist.range(95, 80)", "(ap_uint<18>)hist.range(63, 48) + (ap_uint<18>)hist.range(79, 64)", "combine uses y_d4 of t-1", "b"),
    ("ens_no_rounding", "src/sagru_kernel.h", "* 21845 + 32768;", "* 21845;", "combine truncates instead of rounding", "b"),
    ("ens_hist_not_cleared", "src/sagru_kernel.h", "if (m[7] && j == 0) ens_hist[raddr] = 0;", "(void)raddr;", "RESET_STATE leaves the ensemble history", "b"),
    ("ens_hist_no_shift", "src/sagru_kernel.h", "nh.range(63, 16) = hist.range(47, 0);", "nh.range(63, 16) = hist.range(63, 16);", "y_d2 history not shifted", "b"),
    ("ens_j1_no_shift", "src/sagru_kernel.h", "nh.range(95, 80) = hist.range(79, 64);", "nh.range(95, 80) = y_j1;", "y_d4 history one frame short", "b"),
    ("ens_roi_offset_run", "src/sagru_kernel.h", "int raddr = (int)((ap_uint<20>)n_start / SG_ENS_K);    // ROI address of the history word", "int raddr = 0;", "history address ignores the start offset (frame loop)", "b"),
    ("ens_roi_offset_map", "src/sagru_kernel.h", "  int raddr = (int)((ap_uint<20>)n_start / SG_ENS_K);\n  ap_uint<2> j", "  int raddr = 0;\n  ap_uint<2> j", "history address ignores the start offset (reset)", "b"),
    ("ens_mode1_history", "src/sagru_kernel.h", "          ens_hist[raddr] = nh;", "          if (comb) ens_hist[raddr] = nh;", "history not kept while in mode 1", "b"),
    # cell arithmetic (sagru_core.h)
    # kernel v4 (GPU run): doorbell streaming and the fused readout; configuration s (testbench cfg 6 and 7)
    ("serve_pos_not_advanced", "src/sagru_kernel.h", "        serve_pos += n;\n", "", "served chunks always start at the first slot of the frame", "s"),
    ("serve_done_short", "src/sagru_kernel.h", "      serve_done += take;", "      serve_done += 1;", "a merged call counts as one chunk", "s"),
    ("serve_frame_no_wrap", "src/sagru_kernel.h", "        serve_pos = 0;\n        serve_chunk = 0;\n        ++frames_run;", "        serve_chunk = 0;\n        ++frames_run;", "position not reset at the end of a frame", "s"),
    ("serve_word_offset", "src/sagru_kernel.h", "const int w0 = (int)(serve_pos >> 3);", "const int w0 = 0;", "served chunks read and write the first words of the frame", "s"),
    ("serve_overrun", "src/sagru_kernel.h", "const ap_uint<20> n = fin ? rest :", "const ap_uint<20> n = false ? rest :", "the last (short) chunk runs a full chunk", "s"),
    ("serve_reset_no_sync", "src/sagru_kernel.h", "    serve_done = io.released;\n", "", "SERVE_RESET leaves the done counter", "s"),
    ("serve_chunks_per_frame", "src/sagru_kernel.h", "const ap_uint<16> left = (ap_uint<16>)arg - serve_chunk;", "const ap_uint<16> left = (ap_uint<16>)(arg + 1) - serve_chunk;", "one chunk too many per frame", "s"),
    ("want_fast_stuck", "src/sagru_top.cpp", "  *want_fast = (ap_uint<1>)(clk_auto == 0 ? 1 : 0);\n", "  *want_fast = 1;\n", "the clock request is never dropped", "s"),
    ("ro_wrong_lane", "src/sagru_kernel.h", "(ap_int<8>)rw.range(8 * r + 7, 8 * r)", "(ap_int<8>)rw.range(8 * (r ^ 1) + 7, 8 * (r ^ 1))", "readout weights of channels 0/1 and 2/3 swapped", "s"),
    ("ro_unsigned_weight", "src/sagru_kernel.h", "const ap_int<8> w8 = (ap_int<8>)rw.range(8 * r + 7, 8 * r);", "const ap_int<9> w8 = (ap_uint<8>)rw.range(8 * r + 7, 8 * r);", "readout weights read as unsigned", "s"),
    ("ro_no_clear", "src/sagru_kernel.h", "racc[r] = (ro & 2) ? (ap_int<48>)0 : ro_acc[r];", "racc[r] = ro_acc[r];", "readout sums never cleared", "s"),
    ("ro_always_clear", "src/sagru_kernel.h", "racc[r] = (ro & 2) ? (ap_int<48>)0 : ro_acc[r];", "racc[r] = (ap_int<48>)0;", "readout sums cleared at every call", "s"),
    ("ro_sign", "src/sagru_kernel.h", "dec[r] = ro_acc[r] > 0;", "dec[r] = ro_acc[r] < 0;", "decision with the wrong sign", "s"),
    ("ro_serve_early", "src/sagru_kernel.h", "        serve_pos += n;\n", "        serve_pos += n;\n        io.ro_vld = true;\n", "served chunks update the readout registers before the frame ends", "s"),
    ("ro_load_offset", "src/sagru_kernel.h", "ro_w[n_start + i] = ", "ro_w[i] = ", "LOAD_READOUT ignores the start offset", "s"),
    ("ro_load_upper", "src/sagru_kernel.h", "(ap_uint<32>)payload[i].range(31, 0);", "(ap_uint<32>)payload[i].range(63, 32);", "LOAD_READOUT takes the upper half of the payload word", "s"),
    ("ro_serve_no_clear", "src/sagru_kernel.h", "(io.ro_mode & 5) | (serve_pos == 0 ? 2 : 0);", "(io.ro_mode & 5);", "served frames do not clear the readout sums", "s"),
    ("ro_frames_field", "src/sagru_kernel.h", "io.ro_dec = ((ap_uint<32>)frames_run << 8) | (ap_uint<32>)dec;", "io.ro_dec = (ap_uint<32>)dec;", "frame count missing from the decision register", "s"),
    ("ro_y_despite_flag", "src/sagru_kernel.h", "SG_FRAME(in, out, n_start, n_neurons, n_neurons, (ro & 4) ? 0 : n_neurons, arg, ch_act, 0, ro);", "SG_FRAME(in, out, n_start, n_neurons, n_neurons, n_neurons, arg, ch_act, 0, ro & 3);", "y written although ro_mode bit 2 is set", "s"),
    ("build_id_wrong", "src/sagru_top.cpp", "*build_id = (ap_uint<32>)SG_BUILD_ID;", "*build_id = (ap_uint<32>)SG_BUILD_ID ^ 1;", "wrong build ID", "s"),
    # lane kernel (GPU run G2): configuration l builds src/sagru_lanes.cpp (testbench cfg 0-3)
    ('lane_split_parity', 'src/sagru_lanes.cpp', 'if (((n_start + i) & 1) == 0) x0.write(v); else x1.write(v);', 'if ((i & 1) == 0) x0.write(v); else x1.write(v);', 'the splitter ignores the start address', "l"),
    ('lane_merge_parity', 'src/sagru_lanes.cpp', 'if (((n_start + i) & 1) == 0) v = y0.read(); else v = y1.read();', 'if ((i & 1) == 0) v = y0.read(); else v = y1.read();', 'the merger ignores the start address', "l"),
    ('lane_first_address', 'src/sagru_lanes.cpp', 'const int a0 = (n_start + odd) >> 1, a1 = n_start >> 1;', 'const int a0 = n_start >> 1, a1 = n_start >> 1;', 'lane 0 starts one neuron early at odd start addresses', "l"),
    ('lane_count', 'src/sagru_lanes.cpp', 'const int n0 = odd ? n_neurons / 2 : (n_neurons + 1) / 2;', 'const int n0 = (n_neurons + 1) / 2;', 'lane sizes wrong at odd start addresses', "l"),
    ('lane_wh_copy', 'src/sagru_lanes.cpp', '      Wh_l[1][g][k * SG_H + j] = v;\n', '', "LOAD_BANK leaves lane 1's recurrent weights", "l"),
    ('lane_bias_copy', 'src/sagru_lanes.cpp', '    B_l[1][k][i] = v;\n', '', "LOAD_BANK leaves lane 1's biases", "l"),
    ('lane_bo_copy', 'src/sagru_lanes.cpp', '  BO_l[1][k] = (sg::b_t)payload[p];\n', '', "LOAD_BANK leaves lane 1's readout bias", "l"),
    ('lane_map_address', 'src/sagru_lanes.cpp', 'const ap_uint<19> la = a >> 1;', 'const ap_uint<19> la = a;', 'map commands use the global address inside a lane', "l"),
    ('lane_map_lane', 'src/sagru_lanes.cpp', 'const ap_uint<1> lane = a[0];', 'const ap_uint<1> lane = 0;', 'map commands always write lane 0', "l"),
    ('lane_address_stuck', 'src/sagru_lanes.cpp', '      ++addr;\n      c = 0;', '      c = 0;', 'state address stuck at the first neuron of the lane', "l"),
    ('lane_merge_padding', 'src/sagru_lanes.cpp', 'sg_word_t a = (l == 0) ? (sg_word_t)0 : acc;', 'sg_word_t a = acc;', 'y lanes past neuron n-1 carry stale data', "l"),
    ('lane_reset_ignored', 'src/sagru_lanes.cpp', 'if (m[7]) h_mem_l[lane][la] = 0;', '(void)m;', 'RESET_STATE has no effect', "l"),
    ('lane_bank_ignored', 'src/sagru_lanes.cpp', '      bank = bank_map_l[L][addr];\n', '      bank = 0;\n', 'per-neuron bank select lost', "l"),
    ('lane_chain_column', 'src/sagru_lanes.cpp', 'p = p + Wh_l[L][g][bank * SG_H + col] * h_cur[col];', 'p = p + Wh_l[L][g][bank * SG_H + col] * h_cur[col | 1];', 'the chain reads every second state value twice', "l"),
    ('lane_acc_not_reset', 'src/sagru_lanes.cpp', '(c == 0) ? (sg::acc_t)0 : acc[g]', 'acc[g]', 'running sum not cleared at a new neuron', "l"),
    ('lane_state_not_written', 'src/sagru_lanes.cpp', 'h_mem_l[L][addr] = pack(h_new);', 'h_mem_l[L][addr] = pack(h_cur);', 'state write-back lost', "l"),
    ('lane_status', 'src/sagru_lanes.cpp', '    ++frames_run;\n', '', 'status register not updated', "l"),
    ('lane_build_id', 'src/sagru_lanes.cpp', '*build_id = (ap_uint<32>)SG_BUILD_ID;', '*build_id = (ap_uint<32>)SG_BUILD_ID ^ 1;', 'wrong build ID', "l"),
    # state in DDR (GPU run G3c): configuration d (testbench cfg 0-3, 6, 7, 8)
    ('ddr_stale_first', 'src/sagru_kernel.h', 'const bool house = ddr && (ddr_dirty || !ddr_have);', 'const bool house = ddr && ddr_dirty;', 'the first chunk after a reset is computed before its state has arrived', "d"),
    ('ddr_load_skipped', 'src/sagru_kernel.h', '      ddr_load(st_r + 2 * (int)serve_pos, ddr_cur ? SG_NHALF : 0, 2 * (int)hn);\n', '', 'the prefetch is marked done without fetching', "d"),
    ('ddr_load_wrong_half', 'src/sagru_kernel.h', 'ddr_load(st_r + 2 * (int)serve_pos, ddr_cur ? SG_NHALF : 0, 2 * (int)hn);', 'ddr_load(st_r + 2 * (int)serve_pos, ddr_cur ? 0 : SG_NHALF, 2 * (int)hn);', 'the prefetch fills the half that is still in use', "d"),
    ('ddr_load_wrong_chunk', 'src/sagru_kernel.h', 'ddr_load(st_r + 2 * (int)serve_pos, ddr_cur ? SG_NHALF : 0, 2 * (int)hn);', 'ddr_load(st_r + 2 * (int)ddr_dpos, ddr_cur ? SG_NHALF : 0, 2 * (int)hn);', 'the prefetch fetches the chunk that was just computed', "d"),
    ('ddr_store_skipped', 'src/sagru_kernel.h', '      if (ddr_dirty) ddr_store(st_w + 2 * (int)ddr_dpos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);\n      ddr_dirty = false;\n      const ap_uint<20> hrest', '      ddr_dirty = false;\n      const ap_uint<20> hrest', 'computed chunks are never written back', "d"),
    ('ddr_store_wrong_place', 'src/sagru_kernel.h', '      if (ddr_dirty) ddr_store(st_w + 2 * (int)ddr_dpos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);\n      ddr_dirty = false;\n      const ap_uint<20> hrest', '      if (ddr_dirty) ddr_store(st_w + 2 * (int)serve_pos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);\n      ddr_dirty = false;\n      const ap_uint<20> hrest', "the write-back goes to the next chunk's records", "d"),
    ('ddr_reset_no_flush', 'src/sagru_kernel.h', '    if (ddr_dirty) ddr_store(st_w + 2 * (int)ddr_dpos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);   // nothing computed is lost\n', '', 'SERVE_RESET drops the chunk that was not yet written back', "d"),
    ('ddr_reset_keeps_prefetch', 'src/sagru_kernel.h', '    ddr_dirty = false;\n    ddr_have = false;\n    ddr_cur = 0;', '    ddr_dirty = false;\n    ddr_cur = 0;', 'SERVE_RESET keeps a prefetched chunk (stale after the host edits the records)', "d"),
    ('ddr_bank_lost', 'src/sagru_kernel.h', 'bank_map[addr] = (sg_bank_t)w.range(64 + SG_BANKBITS - 1, 64);', 'bank_map[addr] = 0;', 'the bank of a fetched slot is lost', "d"),
    ('ddr_bank_not_stored', 'src/sagru_kernel.h', '      w.range(64 + SG_BANKBITS - 1, 64) = b;\n', '', 'the write-back clears the bank', "d"),
    ('ddr_word_order', 'src/sagru_kernel.h', '      rec.range(127, 0) = lo;\n      rec.range(191, 128) = w.range(63, 0);\n      h_mem[addr]', '      rec.range(127, 0) = w;\n      rec.range(191, 128) = lo.range(63, 0);\n      h_mem[addr]', 'record words swapped on fetch', "d"),
    ('ddr_late_never', 'src/sagru_kernel.h', '        if (!ddr_idle) ++ddr_late;\n', '', 'late chunks are not counted', "d"),
    ('ddr_late_always', 'src/sagru_kernel.h', '    else if (ddr) {\n      ddr_idle = true;\n    }', '    else if (ddr) {\n    }', 'every chunk counts as late', "d"),
    ('ddr_two_chunks', 'src/sagru_kernel.h', 'const ap_uint<16> take = ddr ? (ap_uint<16>)1 : (fin ? left : (ap_uint<16>)pending);', 'const ap_uint<16> take = fin ? left : (ap_uint<16>)pending;', 'a call computes more chunks than were fetched', "d"),
    ('ddr_half_not_switched', 'src/sagru_kernel.h', '        ddr_cur = ~ddr_cur;\n', '', 'the next chunk is fetched over the one waiting for write-back', "d"),
    ("round_ties_odd", "src/sagru_core.h", "(rem == half && (f & 1) == 1)", "(rem == half && (f & 1) == 0)", "wrong tie rule in rounding"),
    ("round_truncate", "src/sagru_core.h", "if (rem > half || (rem == half && (f & 1) == 1))", "if (false)", "truncation instead of rounding"),
    ("no_upper_saturation", "src/sagru_core.h", "  if (q > hi) q = hi;\n  if (q < lo) q = lo;", "  if (q < lo) q = lo;", "signed upper saturation missing"),
    ("no_lower_saturation", "src/sagru_core.h", "  if (q > hi) q = hi;\n  if (q < lo) q = lo;", "  if (q > hi) q = hi;", "signed lower saturation missing"),
    ("sigmoid_table_short", "src/sagru_core.h", "if (idx > SG_NHALF - 1) idx = SG_NHALF - 1;\n  const ap_uint<SG_GW> v",
     "if (idx > SG_NHALF - 2) idx = SG_NHALF - 2;\n  const ap_uint<SG_GW> v", "sigmoid table clamp one entry short"),
    ("sigmoid_symmetry", "src/sagru_core.h", "return (a < 0) ? (ap_uint<SG_GW>)(((ap_uint<SG_GW + 1>)1 << SG_GF) - v) : v;", "return v;", "sigma(-x) = 1 - sigma(x) lost"),
    ("tanh_odd_symmetry", "src/sagru_core.h", "return (a < 0) ? (h_t)(-v) : v;", "return v;", "tanh(-x) = -tanh(x) lost"),
    ("update_mix", "src/sagru_core.h", "(wide_t)z[i] * ((wide_t)h_old[i] - (wide_t)n)", "(wide_t)z[i] * ((wide_t)h_old[i])", "wrong h' = n + z(h - n)"),
    ("reset_gate_unused", "src/sagru_core.h", "(((wide_t)r[i] * (wide_t)u) << SG_SH_RU)", "((((wide_t)1 << SG_GF) * (wide_t)u) << SG_SH_RU)", "r gate dropped"),
    ("readout_old_state", "src/sagru_core.h", "o += (wide_t)wo[i] * (wide_t)h_new[i];", "o += (wide_t)wo[i] * (wide_t)h_old[i];", "readout from h instead of h'"),
    ("relu_missing", "src/sagru_core.h", "(op > 0) ? (wide_t)((wide_t)op << SG_SH_OP) : (wide_t)0", "(wide_t)((wide_t)op << SG_SH_OP)", "relu dropped (negatives wrap in unsigned y)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="h16d8relu_w12h12")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--collect", action="store_true", help="only read the results of the last run on the board")
    ap.add_argument("--local", action="store_true", help="build and run on this machine (g++ from the AMD install)")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="v2")
    a = ap.parse_args()
    global MUTANTS
    if a.config != "v2":
        if not a.local:
            raise SystemExit("--config a / b runs with --local only")
        if a.tag == "h16d8relu_w12h12":
            a.tag = "h16d8relu_w12h12_v3"
    like = {a.config} | ({"a"} if a.config in ("s", "d") else set()) | ({"s"} if a.config == "d" else set())   # s contains a; d contains s
    if a.config == "l":                                              # lane kernel: only its own file and the shared core
        MUTANTS = [m for m in MUTANTS if m[1] == "src/sagru_core.h" or (len(m) > 5 and m[5] == "l")]
    MUTANTS = [m[:5] for m in MUTANTS if len(m) < 6 or any(c in m[5] for c in like if m[5] != "v2") or (m[5] == "v2" and a.config == "v2")]
    assert len({m[0] for m in MUTANTS}) == len(MUTANTS), "duplicate mutant names in this configuration"
    if a.local:
        return run_local(a)
    rbase = "/home/ubuntu/sagru/csim/mutants"
    if a.collect:
        cli = remote.connect()
        try:
            rc, out, err = remote.run(cli, COLLECT % dict(rb=rbase), echo=False)
        finally:
            cli.close()
        return report(a, out, err)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        stage(a.tag, base)
        cli = remote.connect()
        try:
            remote.run(cli, "rm -rf %s && mkdir -p %s" % (rbase, rbase), echo=False)
            remote.put(cli, base, rbase + "/base")
            for name, f, old, new, _ in MUTANTS:
                src = (base / f).read_text()
                if src.count(old) < 1:      # every occurrence is mutated (e.g. rounding in q_signed and q_unsigned)
                    raise SystemExit("mutant %s: pattern not found in %s" % (name, f))
                p = Path(td) / name / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(src.replace(old, new), newline="\n")
                remote.put(cli, p, "%s/%s/%s" % (rbase, name, f))
            script = r"""
set -u
cd %(rb)s
one() {
  m=$1; d=%(rb)s/w_$m; rm -rf $d; cp -r base $d; cp -r $m/* $d/
  cd $d
  if g++ -std=c++14 -O2 -Wno-unknown-pragmas -DSG_C=4 -DSG_NMAX=64 -Iap_include -Isrc tb/tb_top.cpp src/sagru_top.cpp -o tb_bin 2> build.err; then
    ./tb_bin golden %(tag)s > run.out 2>&1; rc=$?; echo $rc > rc.txt
    echo "$m build_ok rc=$rc $(grep -h 'mismatches' run.out | head -1)"
  else
    echo "$m build_failed"
  fi
}
export -f one
ls -d */ | grep -v -e '^base/' -e '^w_' | tr -d / | xargs -P %(j)d -I{} bash -c 'one {}'
""" % dict(rb=rbase, tag=a.tag, j=a.jobs)
            rc, out, err = remote.run(cli, script, timeout=3600, echo=False)
        finally:
            cli.close()
    return report(a, out, err)


GXX = r"C:\AMDDesignTools\2026.2\tps\mingw\10.0.0\win64.o\nt\bin\g++.exe"
CONFIGS = {"v2": [], "a": ["-DSG_V3_OFFSET", "-DSG_V3_WIDEMAP"], "b": ["-DSG_V3_OFFSET", "-DSG_V3_WIDEMAP", "-DSG_V3_ENS"],
           "s": ["-DSG_V3_OFFSET", "-DSG_V3_WIDEMAP", "-DSG_BUILD_ID=0x1234abcd", "-DSG_V4_SERVE", "-DSG_V4_READOUT"],
           "d": ["-DSG_V3_OFFSET", "-DSG_V3_WIDEMAP", "-DSG_BUILD_ID=0x1234abcd", "-DSG_V4_SERVE", "-DSG_V4_READOUT", "-DSG_V4_DDR"],
           "l": ["-DSG_V3_OFFSET", "-DSG_V3_WIDEMAP", "-DSG_BUILD_ID=0x1234abcd", "-DSG_LANES=2", "-DSG_CHAIN", "-DSG_C=8"]}
KSRC = {"l": "src/sagru_lanes.cpp"}                 # kernel source per configuration (default: sagru_top.cpp)


def run_local(a):
    """Same mutants, built with the MinGW g++ that ships with the AMD tools and run on this machine in parallel."""
    import concurrent.futures as cf
    import os
    import shutil
    import subprocess
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(GXX) + os.pathsep + env.get("PATH", "")      # the matching libstdc++ first

    def one(td, name, f, old, new):
        d = Path(td) / ("w_" + name)
        shutil.copytree(Path(td) / "base", d)
        src = (d / f).read_text()
        if src.count(old) < 1:
            return "%s missing_pattern" % name
        (d / f).write_text(src.replace(old, new), newline="\n")
        b = subprocess.run([GXX, "-std=c++14", "-O2", "-Wno-unknown-pragmas", "-DSG_C=4", "-DSG_NMAX=64"] + CONFIGS[a.config] +
                           ["-Iap_include", "-Isrc", "tb/tb_top.cpp", KSRC.get(a.config, "src/sagru_top.cpp"), "-o", "tb_bin.exe"],
                           cwd=d, capture_output=True, text=True, env=env)
        if b.returncode:
            return "%s build_failed" % name
        try:
            r = subprocess.run([str(d / "tb_bin.exe"), "golden", a.tag], cwd=d, capture_output=True, text=True, env=env, timeout=600)
        except subprocess.TimeoutExpired:
            return "%s build_ok rc=124 timeout (hang counts as caught)" % name
        line = next((l for l in r.stdout.splitlines() if "mismatches" in l), "")
        return "%s build_ok rc=%d %s" % (name, r.returncode, line)

    with tempfile.TemporaryDirectory() as td:
        stage(a.tag, Path(td) / "base")
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            lines = list(ex.map(lambda m: one(td, *m[:4]), MUTANTS))
    return report(a, "\n".join(lines), "")


# Results of a finished run, reconstructed from the files each mutant left (rc.txt, or RESULT lines in run.out).
COLLECT = r"""
cd %(rb)s
for d in w_*; do
  m=${d#w_}
  if [ ! -x $d/tb_bin ]; then echo "$m build_failed"; continue; fi
  if [ -f $d/rc.txt ]; then rc=$(cat $d/rc.txt)
  elif grep -q 'RESULT PASS' $d/run.out 2>/dev/null; then rc=0
  elif grep -q 'RESULT FAIL' $d/run.out 2>/dev/null; then rc=1
  else rc=unknown; fi
  echo "$m build_ok rc=$rc $(grep -h 'mismatches' $d/run.out 2>/dev/null | head -1)"
done
"""


def report(a, out, err):
    rows, lines = [], []
    by = {l.split()[0]: l for l in out.strip().splitlines() if l.strip()}
    for name, f, old, new, what in MUTANTS:
        l = by.get(name, name + " no_result")
        status = l.split()[1]
        rcv = l.split()[2][3:] if status == "build_ok" else ""
        if status != "build_ok" or rcv == "unknown":     # a mutant that does not build or run is an error, not a kill
            raise SystemExit("mutant %s did not build or run: %s (see build.err on the board)" % (name, l))
        killed = rcv != "0"                 # any failing exit (mismatch rc=1, or a crash) means the test caught it
        rows.append(dict(mutant=name, models=what, file=f, result=l.split(" ", 1)[1] if " " in l else l,
                         killed=int(killed)))
        lines.append("%-22s %-8s %s" % (name, "KILLED" if killed else "SURVIVED", l.split(" ", 1)[1] if " " in l else l))
    suffix = "" if a.config == "v2" else "_v3" + a.config
    path = ROOT / "results" / ("csim_mutants%s.csv" % suffix)
    notes = {r["mutant"]: r.get("note", "") for r in csv.DictReader(open(path))} if path.exists() else {}
    for r in rows:                              # hand-written notes (equivalent mutants) survive a rerun
        r["note"] = notes.get(r["mutant"], "")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = "tag %s, %d mutants\n%s\n" % (a.tag, len(rows), "\n".join(lines))
    if err.strip():
        text += "[stderr]\n" + err
    (ROOT / "results" / "logs" / ("csim_mutants%s.log" % suffix)).write_text(text, encoding="utf-8")
    print(text)
    surv = [r["mutant"] for r in rows if not r["killed"]]
    print("survivors:", surv or "none")
    return 1 if surv else 0


if __name__ == "__main__":
    sys.exit(main())
