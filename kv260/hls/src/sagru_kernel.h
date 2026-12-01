// Shared core of the SA-GRU kernels: on-chip state, weight banks, the four commands and the frame loop.
// Included by exactly one top file per build:
//   hls/src/sagru_top.cpp   m_axi + s_axilite (x[], y[] in memory)            -> sagru_top
//   hls/src/sagru_axis.cpp  AXI4-Stream in/out + s_axilite (for an AXI DMA)   -> sagru_axis
// Before including this file, the top file defines the frame I/O used by RUN_FRAME:
//   sg::x_t sg_read(IN in, int n);                       newest sample of neuron n (called once per neuron, in order)
//   void sg_write(OUT out, int n, sg::y_t v, bool last); rate of neuron n (last = final neuron of the frame)
// Bit-exact with ref/fixed_gru.py: checked by hls/tb/tb_top.cpp against ref/golden.
//
// Commands (one per call, s_axilite `cmd`):
//   SG_RUN_FRAME     x[n] -> y[n] for n < n_neurons, neuron n uses bank_map[n]; status = frames run so far
//   SG_LOAD_BANK     bank `arg` <- payload[0 .. SG_PAYLOAD) (int64 words, order: W_ih, W_hh, b, b_hn, w_o, b_o;
//                    see ref/export_golden.payload). Loading a bank that no neuron uses (a shadow bank) does not
//                    disturb a running stream: the swap is the next SG_SET_BANKMAP.
//   SG_RESET_STATE   h[n] <- 0 for every n < n_neurons with nmap[n] bit 7 set
//   SG_SET_BANKMAP   bank_map[n] <- nmap[n] bits 1:0 (bits 2:0 when SG_NBANK > 4) for n < n_neurons
//   SG_NOP           (builds with SG_BUILD_ID) nothing; the call still writes the status and build_id registers
//
// Kernel v3 (overnight run O2), compile-time flags; with none of them defined this file is the v2 kernel:
//   SG_V3_OFFSET   register n_start: every command works on neurons n_start .. n_start + n_neurons - 1; x, y and nmap
//                  are indexed from 0 for the first neuron of the call. Several passes per frame and subset updates
//                  become possible. The host keeps n_start + n_neurons <= SG_NMAX.
//   SG_V3_WIDEMAP  nmap is read as 128-bit words through a burst reader (16 neurons per word; on a little-endian
//                  host the same byte array as before, padded to 16 bytes): about 1 cycle per neuron for
//                  SET_BANKMAP and RESET_STATE instead of about 8.5.
//   SG_NBANK = 8   (from the generated header) eight bank slots, 3-bit bank map.
//   SG_V3_ENS      (needs the two flags above) register ens_mode for delay ensembles of SG_ENS_K = 3 slots per ROI
//                  (slot 3r + j of ROI r; the bank of each slot comes from bank_map as usual; n_start and n_neurons
//                  are multiples of 3, a trailing partial ROI is not processed):
//                    0  off
//                    1  input forwarding: x holds one value per ROI, fed to its three slots; y holds the three raw
//                       outputs per ROI as before
//                    2  forwarding + on-chip combine: y holds ONE value per ROI,
//                         avg[t] = ((y_j0[t-4] + y_j1[t-2] + y_j2[t]) * 21845 + 32768) >> 16
//                       (slots j = 0 / 1 / 2 carry the d = 2 / 4 / 6 banks; the rounded third of ref/export_ensemble_stream.py)
//                  The per-ROI history (y_j0 of the last four frames, y_j1 of the last two; one 96-bit word per ROI
//                  in block RAM) is updated in modes 1 and 2, and RESET_STATE of the first slot of a ROI clears it,
//                  so the terms before a reset count as zero.
// Kernel v4 (GPU run G3 / G3b), compile-time flags on top of SG_V3_OFFSET + SG_V3_WIDEMAP + SG_BUILD_ID:
//   SG_V4_SERVE    doorbell streaming. The host starts SG_SERVE once with auto-restart (ap_ctrl = 0x81) and then only
//                  increments the register `released` (chunks released so far, modulo 2^32). Every (re)start of the
//                  kernel compares it with its own count `done`: if chunks are pending it runs them in one go, from
//                  the position where the previous call stopped, and never past the end of the frame:
//                    n_neurons  slots per frame        n_start  address of the frame's first slot
//                    chunk_n    slots per chunk (a multiple of 8; the last chunk of a frame may be shorter)
//                    arg        chunks per frame
//                  x and y point at the whole frame; the kernel reads and writes the words of its range. A call with
//                  nothing pending returns after a few cycles. SG_SERVE_RESET sets the position to the start of a
//                  frame and done = released. Output port want_fast (to the clock gate hw/vivado/sg_clkgate.v): 1
//                  from the first cycle of any call that has work until its end; between calls it is 0 when the
//                  register clk_auto is 1, and stays 1 when clk_auto is 0 (the clock then always runs at full rate).
//   SG_V4_READOUT  fused readout: four int8 weights per slot (SG_LOAD_READOUT: n_neurons 64-bit payload words, the
//                  low 32 bits are the four weights of slot n_start + i), four running sums of weight * output.
//                  ro_mode bit 0: accumulate; bit 1: clear the sums before this call (ignored by SG_SERVE, which
//                  clears them at the first chunk of a frame); bit 2: do not write y (the host only wants the
//                  decision). Registers ro_sum0..3 and ro_dec (bits 3:0 = sum > 0, bits 31:8 = frames run) are
//                  written at the end of every RUN_FRAME call with bit 0 set, and by SG_SERVE at the end of a frame.
// With SG_GLOBAL_BANK defined, RUN_FRAME uses bank `arg` for every neuron instead of the map (variant K4).
// h_active (K2, runtime-scalable): RUN_FRAME walks only ceil(h_active / C) column chunks per neuron, so a model with
// fewer hidden units runs faster in the same build (synthesized for SG_H = H_MAX). The host must load banks that are
// zero-padded to SG_H (ref/export_golden.py --pad): padded units then stay exactly 0. h_active <= 0 or > SG_H means SG_H.
//
// Dependence argument for h_mem (inter-iteration dependence) in RUN_FRAME:
//   neuron n is read exactly once (chunk c == 0, iteration n*CH) and written exactly once (c == CH - 1,
//   iteration n*CH + CH - 1) per call. Different neurons touch different addresses, and the same neuron is next
//   read only in the next call, after this one has finished. So there is no true inter-iteration dependence on
//   h_mem inside a call. Test: tb_top runs N = 1 (every call touches one neuron), N = 2 and all neurons.
#pragma once
#include "sagru_core.h"
#include <ap_int.h>
#if defined(SG_V3_WIDEMAP) || defined(SG_V3_ENS)
#include <hls_stream.h>
#endif
#if defined(SG_V3_ENS) && !(defined(SG_V3_WIDEMAP) && defined(SG_V3_OFFSET))
#error "SG_V3_ENS needs SG_V3_WIDEMAP and SG_V3_OFFSET"
#endif
#if SG_NBANK > 8
#error "the bank map holds at most 8 banks"
#endif
#if SG_NBANK > 4
#define SG_BANKBITS 3
#else
#define SG_BANKBITS 2
#endif
typedef ap_uint<SG_BANKBITS> sg_bank_t;
#ifdef SG_V3_WIDEMAP
typedef ap_uint<128> sg_nmap_t;   // 16 neurons per word: neuron 16w + l in bits 8l+7 : 8l
#else
typedef ap_uint<8> sg_nmap_t;
#endif
#ifndef SG_NMAX
#define SG_NMAX 64            // neurons per call in this build; the analytic model uses larger values
#endif
#ifndef SG_C
#define SG_C 4                // recurrent columns per cycle
#endif
#define SG_CH ((SG_H + SG_C - 1) / SG_C)
#define SG_NWI (3 * SG_H * SG_D)
#define SG_NWH (3 * SG_H * SG_H)
#define SG_PAYLOAD (SG_NWI + SG_NWH + 3 * SG_H + SG_H + SG_H + 1)

enum { SG_RUN_FRAME = 0, SG_LOAD_BANK = 1, SG_RESET_STATE = 2, SG_SET_BANKMAP = 3, SG_NOP = 4, SG_SERVE = 5, SG_SERVE_RESET = 6,
       SG_LOAD_READOUT = 7 };
#if (defined(SG_V4_SERVE) || defined(SG_V4_READOUT)) && !(defined(SG_V3_WIDEMAP) && defined(SG_V3_OFFSET) && defined(SG_BUILD_ID))
#error "SG_V4_SERVE and SG_V4_READOUT need SG_V3_OFFSET, SG_V3_WIDEMAP and SG_BUILD_ID"
#endif
#if defined(SG_V4_DDR) && !defined(SG_V4_SERVE)
#error "SG_V4_DDR needs SG_V4_SERVE"
#endif
#if defined(SG_V4_READOUT) && defined(SG_V3_ENS)
#error "the fused readout is not combined with the ensemble modes"
#endif
// Extra registers of kernel v4, passed through the dispatcher (all zero / unused in other builds).
struct sg_io_t {
  ap_uint<32> released = 0;        // in: chunks released by the host (SG_SERVE)
  int chunk_n = 0;                 // in: slots per chunk
  int ro_mode = 0;                 // in: readout mode bits
  ap_uint<32> done = 0;            // out: chunks completed
  bool ro_vld = false;             // out: the readout registers are to be written by this call
  ap_uint<32> ro_dec = 0;
  ap_int<64> ro_sum[4];
  int ddr_mode = 0;                // in: 1 = the state lives in DDR (SG_V4_DDR)
  ap_uint<32> late = 0;            // out: chunks whose state was not on chip before their release
};

// Persistent on-chip state (static across calls). With SG_COSIM it is internal to the kernel (C/RTL co-simulation
// cannot model a testbench that reads the kernel's memories); otherwise the C testbench reads h_mem for its state check.
#ifdef SG_COSIM
#define SG_STATE_LINKAGE static
#else
#define SG_STATE_LINKAGE
#endif
SG_STATE_LINKAGE ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];  // packed hidden state, one word per neuron (URAM)
SG_STATE_LINKAGE sg_bank_t bank_map[SG_NMAX];           // per-neuron bank (BRAM)
#ifdef SG_V3_ENS
#define SG_ENS_K 3
#define SG_NROI ((SG_NMAX + SG_ENS_K - 1) / SG_ENS_K)
// per ROI: y of slot 0 at t-1 .. t-4 in bits 15:0 .. 63:48, y of slot 1 at t-1, t-2 in bits 79:64, 95:80 (BRAM)
SG_STATE_LINKAGE ap_uint<96> ens_hist[SG_NROI];
#endif
static sg::w_t Wi_m[SG_NBANK][SG_NWI];                // per-bank parameters; element dimension partitioned,
static sg::b_t B_m[SG_NBANK][3 * SG_H];               // so each element is a small memory of depth NBANK
static sg::b_t BHN_m[SG_NBANK][SG_H];
static sg::w_t WO_m[SG_NBANK][SG_H];
static sg::b_t BO_m[SG_NBANK];
static sg::w_t Wh_m[3 * SG_H][SG_NBANK * SG_H];        // row g, column bank*H + j: rows in parallel, C columns per cycle
static ap_uint<32> frames_run = 0;
#ifdef SG_V4_SERVE
static ap_uint<32> serve_done = 0;                    // chunks completed (compared with the host's `released`)
static ap_uint<20> serve_pos = 0;                     // slots of the current frame already processed
static ap_uint<16> serve_chunk = 0;                   // chunks of the current frame already processed
#endif
#ifdef SG_V4_READOUT
SG_STATE_LINKAGE ap_uint<32> ro_w[SG_NMAX];           // four int8 readout weights per slot (BRAM)
static ap_int<48> ro_acc[4] = {0, 0, 0, 0};           // running sums of the current frame
#endif

static void unpack(const ap_uint<SG_H * SG_HW> &w, sg::h_t h[SG_H]) {
#pragma HLS INLINE
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    h[i] = (sg::h_t)w.range((i + 1) * SG_HW - 1, i * SG_HW);
  }
}

static ap_uint<SG_H * SG_HW> pack(const sg::h_t h[SG_H]) {
#pragma HLS INLINE
  ap_uint<SG_H * SG_HW> w = 0;
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    w.range((i + 1) * SG_HW - 1, i * SG_HW) = (ap_uint<SG_HW>)h[i].range(SG_HW - 1, 0);
  }
  return w;
}

static void load_bank(const ap_int<64> *payload, int k) {
  int p = 0;
LOAD_WI:
  for (int i = 0; i < SG_NWI; ++i) {
#pragma HLS PIPELINE II=1
    Wi_m[k][i] = (sg::w_t)payload[p++];
  }
LOAD_WH_R:
  for (int g = 0; g < 3 * SG_H; ++g) {
  LOAD_WH_C:
    for (int j = 0; j < SG_H; ++j) {
#pragma HLS PIPELINE II=1
      Wh_m[g][k * SG_H + j] = (sg::w_t)payload[p++];
    }
  }
LOAD_B:
  for (int i = 0; i < 3 * SG_H; ++i) {
#pragma HLS PIPELINE II=1
    B_m[k][i] = (sg::b_t)payload[p++];
  }
LOAD_BHN:
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS PIPELINE II=1
    BHN_m[k][i] = (sg::b_t)payload[p++];
  }
LOAD_WO:
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS PIPELINE II=1
    WO_m[k][i] = (sg::w_t)payload[p++];
  }
  BO_m[k] = (sg::b_t)payload[p];
}

// Neurons n_start .. n_start + n_neurons - 1 (addr = n_start + n is kept as a counter, so no adder sits on the
// memory address path). ens_mode: see the header (0 unless SG_V3_ENS).
template <class IN, class OUT>
static void run_frame(IN &in, OUT &out, int n_start, int n_neurons, int global_bank, int ch_act, int ens_mode, int ro = 0) {
  sg::h_t h_cur[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_cur complete
  sg::acc_t acc[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc complete
  sg_bank_t bank = 0;
  sg::x_t xv = 0;
  int n = 0, c = 0;
  int addr = n_start;
#ifdef SG_V3_ENS
  const bool ens = ens_mode != 0, comb = ens_mode == 2;
  ap_uint<2> j = 0;                                      // slot inside the ROI
  int r = 0;                                             // ROI index inside the call (x index; y index in mode 2)
  int raddr = (int)((ap_uint<20>)n_start / SG_ENS_K);    // ROI address of the history word
  ap_uint<96> hist = 0;
  ap_uint<16> y_j0 = 0, y_j1 = 0;
#endif
#ifdef SG_V4_READOUT
  const bool ro_on = (ro & 1) != 0, ro_out = (ro & 4) == 0;
  ap_int<48> racc[4];
#pragma HLS ARRAY_PARTITION variable=racc complete
  for (int r = 0; r < 4; ++r) {
#pragma HLS UNROLL
    racc[r] = (ro & 2) ? (ap_int<48>)0 : ro_acc[r];
  }
  ap_uint<32> rw = 0;
#endif
LOOP_NC:
  for (int k = 0; k < n_neurons * ch_act; ++k) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=h_mem inter false
#ifdef SG_V3_ENS
#pragma HLS DEPENDENCE variable=ens_hist inter false
#endif
    if (c == 0) {
#ifdef SG_GLOBAL_BANK
      bank = (sg_bank_t)global_bank;
#else
      bank = bank_map[addr];
#endif
#ifdef SG_V3_ENS
      if (!ens || j == 0) xv = sg_read(in, ens ? r : n);                // ensemble modes: one input per ROI ...
      if (ens && j == 0) hist = ens_hist[raddr];                        // ... and one history word
#else
      xv = sg_read(in, n);
#endif
      unpack(h_mem[addr], h_cur);
#ifdef SG_V4_READOUT
      rw = ro_w[addr];
#endif
    }
    // Per gate row: the C products of this chunk are summed first, then added to the running sum in one add
    // (zero on the first chunk). Keeping the loop-carried part to a single add lets the loop reach II = 1.
    sg::acc_t acc_now[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc_now complete
    for (int g = 0; g < 3 * SG_H; ++g) {
#pragma HLS UNROLL
      sg::wide_t p = 0;
      for (int j = 0; j < SG_C; ++j) {
#pragma HLS UNROLL
        const int col = c * SG_C + j;
        if (col < SG_H) p += (sg::wide_t)Wh_m[g][bank * SG_H + col] * (sg::wide_t)h_cur[col];   // exact; SG_SH_HH is 0
      }
      const sg::acc_t prev = (c == 0) ? (sg::acc_t)0 : acc[g];
      acc_now[g] = prev + (sg::acc_t)p;
      acc[g] = acc_now[g];
    }
    if (c == ch_act - 1) {
      sg::h_t h_new[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_new complete
      sg::y_t yv;
      sg::sg_update(Wi_m[bank], B_m[bank], BHN_m[bank], WO_m[bank], BO_m[bank], acc_now, xv, h_cur, h_new, yv);
      h_mem[addr] = pack(h_new);
      const bool last = n == n_neurons - 1;
#ifdef SG_V3_ENS
      const ap_uint<16> y16 = (ap_uint<16>)yv;
      ap_uint<16> wv = y16;
      int widx = n;
      bool wr = true;
      if (comb) {                                                        // one averaged value per ROI, at its last slot
        const ap_uint<18> s = (ap_uint<18>)hist.range(63, 48) + (ap_uint<18>)hist.range(95, 80) + (ap_uint<18>)y16;
        const ap_uint<34> m = (ap_uint<34>)s * 21845 + 32768;            // rounded s / 3 in Q16; fits 32 bits
        wv = (ap_uint<16>)(m >> 16);
        widx = r;
        wr = j == SG_ENS_K - 1;
      }
      if (wr) sg_write(out, widx, (sg::y_t)wv, last);
      if (ens) {
        if (j == 0) {
          y_j0 = y16;
        } else if (j == 1) {
          y_j1 = y16;
        } else {
          ap_uint<96> nh;
          nh.range(15, 0) = y_j0;
          nh.range(63, 16) = hist.range(47, 0);
          nh.range(79, 64) = y_j1;
          nh.range(95, 80) = hist.range(79, 64);
          ens_hist[raddr] = nh;
        }
        if (j == SG_ENS_K - 1) { j = 0; ++r; ++raddr; } else { ++j; }
      }
#else
#ifdef SG_V4_READOUT
      // The output goes straight into the four readout sums (weights are signed 8 bit, outputs unsigned 16 bit);
      // the only loop-carried part is one 48-bit add per sum.
      if (ro_on)
        for (int r = 0; r < 4; ++r) {
#pragma HLS UNROLL
          const ap_int<8> w8 = (ap_int<8>)rw.range(8 * r + 7, 8 * r);
          const ap_int<25> pr = w8 * (ap_int<17>)(ap_uint<16>)yv;
          racc[r] += pr;
        }
      if (ro_out) sg_write(out, n, yv, last);
#else
      sg_write(out, n, yv, last);
#endif
#endif
      ++n;
      ++addr;
      c = 0;
    } else {
      ++c;
    }
  }
#ifdef SG_V4_READOUT
  for (int r = 0; r < 4; ++r) {
#pragma HLS UNROLL
    ro_acc[r] = racc[r];
  }
#endif
}

// The frame call is a hook: sagru_top.cpp wraps the frame loop in a dataflow region with burst reader and writer
// (#define SG_FRAME before including this header); by default it is the frame loop itself. nx / ny: number of x
// values read and y values written (they differ from n_neurons only in the ensemble modes).
template <class IN, class OUT>
static void run_frame_plain(IN &in, OUT &out, int n_start, int n_neurons, int, int, int global_bank, int ch_act, int ens_mode, int ro = 0) {
#pragma HLS INLINE
  run_frame(in, out, n_start, n_neurons, global_bank, ch_act, ens_mode, ro);
}
#ifndef SG_AT
#define SG_AT(p, words) (p)        // frame I/O at a word offset: only the memory-mapped top supports it
#endif
#ifndef SG_FRAME
#define SG_FRAME run_frame_plain
#endif

#ifdef SG_V3_WIDEMAP
// SET_BANKMAP / RESET_STATE with a burst reader: 16 map bytes per 128-bit word, one neuron per cycle.
static void sg_map_read(const sg_nmap_t *nmap, hls::stream<sg_nmap_t> &ms, int n_neurons) {
MAP_READ:
  for (int w = 0; w < (n_neurons + 15) / 16; ++w) {
#pragma HLS PIPELINE II=1
    ms.write(nmap[w]);
  }
}

static void sg_map_apply(hls::stream<sg_nmap_t> &ms, int n_start, int n_neurons, bool reset) {
  sg_nmap_t cur = 0;
  int addr = n_start;
#ifdef SG_V3_ENS
  int raddr = (int)((ap_uint<20>)n_start / SG_ENS_K);
  ap_uint<2> j = (ap_uint<2>)((ap_uint<20>)n_start % SG_ENS_K);
#endif
MAP_APPLY:
  for (int n = 0; n < n_neurons; ++n) {
#pragma HLS PIPELINE II=1
    if ((n & 15) == 0) cur = ms.read();
    const ap_uint<8> m = (ap_uint<8>)(cur >> (8 * (n & 15)));
    if (reset) {
      if (m[7]) h_mem[addr] = 0;
#ifdef SG_V3_ENS
      if (m[7] && j == 0) ens_hist[raddr] = 0;           // the first slot of a ROI also clears its ensemble history
#endif
    } else {
      bank_map[addr] = m.range(SG_BANKBITS - 1, 0);
    }
#ifdef SG_V3_ENS
    if (j == SG_ENS_K - 1) { j = 0; ++raddr; } else { ++j; }
#endif
    ++addr;
  }
}

// Both stages move exactly ceil(n_neurons / 16) words, so the FIFO drains and the region cannot deadlock.
static void sg_map(const sg_nmap_t *nmap, int n_start, int n_neurons, bool reset) {
#pragma HLS DATAFLOW
  hls::stream<sg_nmap_t> ms("ms");
#pragma HLS STREAM variable=ms depth=16
  sg_map_read(nmap, ms, n_neurons);
  sg_map_apply(ms, n_start, n_neurons, reset);
}
#endif

#ifdef SG_V4_DDR
// ---- State in DDR (GPU run G3c). The whole state lives in a DDR buffer of 256-bit records, two bus words per slot:
//   word 2s     = state bits 127:0
//   word 2s + 1 = state bits 191:128 in bits 63:0, the slot's bank in bits 64 + SG_BANKBITS - 1 : 64, zeros above.
// The on-chip state memory and bank map become a cache of two halves (addresses 0 .. SG_NHALF - 1 and SG_NHALF ..).
// SG_SERVE with ddr_mode = 1 then alternates between two kinds of call:
//   housekeeping  if a computed chunk has not been written back, write it back; then fetch the next chunk of the
//                 frame into the free half. Runs as soon as the kernel restarts after a chunk, without a release.
//   work          when the next chunk is released and its state is on chip: compute it from the cache half (one
//                 chunk per call, at most SG_NHALF slots), mark it for write-back, switch halves.
// A chunk counts as late when no idle call lay between the end of its prefetch and its work call, that is, when the
// host had released it before (or just as) its state arrived. The count is in the register `late`.
// Changing records from the host (reset, bank change) needs the kernel stopped and an SG_SERVE_RESET first: the
// reset writes back what is still on chip and forgets the prefetched chunk.
#if SG_H * SG_HW > 192
#error "a DDR state record holds 192 state bits"
#endif
#define SG_NHALF (SG_NMAX / 2)
static ap_uint<1> ddr_cur = 0;                        // cache half of the next chunk to compute
static bool ddr_have = false;                         // that chunk's state has been fetched
static bool ddr_dirty = false;                        // a computed chunk waits for its write-back ...
static ap_uint<1> ddr_dhalf = 0;                      // ... in this half,
static ap_uint<20> ddr_dpos = 0, ddr_dn = 0;          // ... at this slot offset of the frame, this many slots
static bool ddr_idle = false;                         // an idle call has happened since the last prefetch
static ap_uint<32> ddr_late = 0;

static void ddr_rd(const sg_word_t *st, hls::stream<sg_word_t> &ws, int nw) {
DDR_RD:
  for (int w = 0; w < nw; ++w) {
#pragma HLS PIPELINE II=1
    ws.write(st[w]);
  }
}

static void ddr_fill(hls::stream<sg_word_t> &ws, int base, int nw) {
  sg_word_t lo = 0;
  int addr = base;
DDR_FILL:
  for (int i = 0; i < nw; ++i) {
#pragma HLS PIPELINE II=1
    const sg_word_t w = ws.read();
    if ((i & 1) == 0) {
      lo = w;
    } else {
      ap_uint<192> rec;
      rec.range(127, 0) = lo;
      rec.range(191, 128) = w.range(63, 0);
      h_mem[addr] = (ap_uint<SG_H * SG_HW>)rec;
      bank_map[addr] = (sg_bank_t)w.range(64 + SG_BANKBITS - 1, 64);
      ++addr;
    }
  }
}

// Both stages move exactly nw = 2 * (slots) words, so the FIFO drains.
static void ddr_load(const sg_word_t *st, int base, int nw) {
#pragma HLS DATAFLOW
  hls::stream<sg_word_t> ws("ddr_ls");
#pragma HLS STREAM variable=ws depth=32
  ddr_rd(st, ws, nw);
  ddr_fill(ws, base, nw);
}

static void ddr_drain(int base, int nw, hls::stream<sg_word_t> &ws) {
  ap_uint<192> rec = 0;
  sg_bank_t b = 0;
  int addr = base;
DDR_DRAIN:
  for (int i = 0; i < nw; ++i) {
#pragma HLS PIPELINE II=1
    if ((i & 1) == 0) {
      rec = (ap_uint<192>)h_mem[addr];
      b = bank_map[addr];
      ws.write((sg_word_t)rec.range(127, 0));
    } else {
      sg_word_t w = 0;
      w.range(63, 0) = rec.range(191, 128);
      w.range(64 + SG_BANKBITS - 1, 64) = b;
      ws.write(w);
      ++addr;
    }
  }
}

static void ddr_wr(hls::stream<sg_word_t> &ws, sg_word_t *st, int nw) {
DDR_WR:
  for (int w = 0; w < nw; ++w) {
#pragma HLS PIPELINE II=1
    st[w] = ws.read();
  }
}

static void ddr_store(sg_word_t *st, int base, int nw) {
#pragma HLS DATAFLOW
  hls::stream<sg_word_t> ws("ddr_ss");
#pragma HLS STREAM variable=ws depth=32
  ddr_drain(base, nw, ws);
  ddr_wr(ws, st, nw);
}
#define SG_DDR_PARAMS , const sg_word_t *st_r, sg_word_t *st_w
#else
#define SG_DDR_PARAMS
#endif

// The body of both top functions (storage directives and command dispatch); inlined into the top.
// n_start and ens_mode are 0 in builds without SG_V3_OFFSET / SG_V3_ENS.
template <class IN, class OUT>
static void sg_dispatch(IN &in, OUT &out, const ap_int<64> *payload, const sg_nmap_t *nmap, int cmd, int arg,
                        int n_neurons, int h_active, ap_uint<32> *status, int n_start, int ens_mode, sg_io_t &io SG_DDR_PARAMS) {
#pragma HLS INLINE
#ifdef SG_STATE_BRAM                                  // experiment / small builds: state in block RAM
#pragma HLS BIND_STORAGE variable=h_mem type=ram_2p impl=bram
#else
#pragma HLS BIND_STORAGE variable=h_mem type=ram_2p impl=uram
#endif
#pragma HLS ARRAY_PARTITION variable=Wi_m complete dim=2
#pragma HLS ARRAY_PARTITION variable=B_m complete dim=2
#pragma HLS ARRAY_PARTITION variable=BHN_m complete dim=2
#pragma HLS ARRAY_PARTITION variable=WO_m complete dim=2
#pragma HLS ARRAY_PARTITION variable=Wh_m complete dim=1
#pragma HLS ARRAY_PARTITION variable=Wh_m cyclic factor=SG_C dim=2
// Keep the (small) weight memories in LUTRAM; without this HLS turns them into registers and wide multiplexers.
// One port is enough: LOAD_BANK writes and RUN_FRAME reads never overlap.
#pragma HLS BIND_STORAGE variable=Wh_m type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=Wi_m type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=B_m type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=BHN_m type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=WO_m type=ram_1p impl=lutram
#ifdef SG_V3_ENS
// latency 3: registered read of the block-RAM cascade (53 BRAM36 at 19,114 ROIs). The unregistered read was the
// failing path of both variant B builds of the overnight run; the value is needed only several cycles later.
#pragma HLS BIND_STORAGE variable=ens_hist type=ram_s2p impl=bram latency=3
#endif
#ifdef SG_V4_READOUT
#pragma HLS BIND_STORAGE variable=ro_w type=ram_1p impl=bram latency=3
#endif
  if (cmd == SG_LOAD_BANK) {
    load_bank(payload, arg);
#ifdef SG_V3_WIDEMAP
  } else if (cmd == SG_RESET_STATE || cmd == SG_SET_BANKMAP) {
    sg_map(nmap, n_start, n_neurons, cmd == SG_RESET_STATE);
#else
  } else if (cmd == SG_RESET_STATE) {
  RESET:
    for (int n = 0; n < n_neurons; ++n) {
#pragma HLS PIPELINE II=1
      if (nmap[n][7]) h_mem[n_start + n] = 0;
    }
  } else if (cmd == SG_SET_BANKMAP) {
  BANKMAP:
    for (int n = 0; n < n_neurons; ++n) {
#pragma HLS PIPELINE II=1
      bank_map[n_start + n] = nmap[n].range(SG_BANKBITS - 1, 0);
    }
#endif
#ifdef SG_BUILD_ID
  } else if (cmd == SG_NOP) {
#endif
#ifdef SG_V4_READOUT
  } else if (cmd == SG_LOAD_READOUT) {
  LOAD_RO:
    for (int i = 0; i < n_neurons; ++i) {
#pragma HLS PIPELINE II=1
      ro_w[n_start + i] = (ap_uint<32>)payload[i].range(31, 0);
    }
#endif
#ifdef SG_V4_SERVE
  } else if (cmd == SG_SERVE_RESET) {
#ifdef SG_V4_DDR
    if (ddr_dirty) ddr_store(st_w + 2 * (int)ddr_dpos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);   // nothing computed is lost
    ddr_dirty = false;
    ddr_have = false;
    ddr_cur = 0;
    ddr_idle = false;
    ddr_late = 0;
#endif
    serve_pos = 0;
    serve_chunk = 0;
    serve_done = io.released;
  } else if (cmd == SG_SERVE) {
    const ap_uint<32> pending = io.released - serve_done;
#ifdef SG_V4_DDR
    const bool ddr = io.ddr_mode != 0;
    const bool house = ddr && (ddr_dirty || !ddr_have);
#else
    const bool ddr = false, house = false;
#endif
    if (house) {
#ifdef SG_V4_DDR
      if (ddr_dirty) ddr_store(st_w + 2 * (int)ddr_dpos, ddr_dhalf ? SG_NHALF : 0, 2 * (int)ddr_dn);
      ddr_dirty = false;
      const ap_uint<20> hrest = (ap_uint<20>)n_neurons - serve_pos, hcn = (ap_uint<20>)io.chunk_n;
      const ap_uint<20> hn = hrest < hcn ? hrest : hcn;                 // slots of the next chunk
      ddr_load(st_r + 2 * (int)serve_pos, ddr_cur ? SG_NHALF : 0, 2 * (int)hn);
      ddr_have = true;
      ddr_idle = false;
#endif
    } else if (pending != 0) {
      const int ch_act = (h_active <= 0 || h_active > SG_H) ? SG_CH : (h_active + SG_C - 1) / SG_C;
      const ap_uint<16> left = (ap_uint<16>)arg - serve_chunk;          // chunks left in this frame
      const bool fin = ddr ? (left == 1) : (pending >= (ap_uint<32>)left);   // this call completes the frame
      const ap_uint<16> take = ddr ? (ap_uint<16>)1 : (fin ? left : (ap_uint<16>)pending);
      const ap_uint<20> rest = (ap_uint<20>)n_neurons - serve_pos;
      const ap_uint<20> n = fin ? rest : (ap_uint<20>)((ap_uint<32>)take * (ap_uint<16>)io.chunk_n);
      const int w0 = (int)(serve_pos >> 3);                              // first bus word of the range in x and y
#ifdef SG_V4_READOUT
      const int ro = (io.ro_mode & 5) | (serve_pos == 0 ? 2 : 0);
#else
      const int ro = 0;
#endif
#ifdef SG_V4_DDR
      const int a_first = ddr ? (ddr_cur ? SG_NHALF : 0) : n_start + (int)serve_pos;   // DDR mode: the cache half
#else
      const int a_first = n_start + (int)serve_pos;
#endif
      SG_FRAME(SG_AT(in, w0), SG_AT(out, w0), a_first, (int)n, (int)n, (ro & 4) ? 0 : (int)n, 0, ch_act, 0, ro);
#ifdef SG_V4_DDR
      if (ddr) {
        if (!ddr_idle) ++ddr_late;
        ddr_dirty = true;
        ddr_dhalf = ddr_cur;
        ddr_dpos = serve_pos;
        ddr_dn = n;
        ddr_cur = ~ddr_cur;
        ddr_have = false;
      }
#endif
      serve_done += take;
      if (fin) {
        serve_pos = 0;
        serve_chunk = 0;
        ++frames_run;
#ifdef SG_V4_READOUT
        io.ro_vld = (ro & 1) != 0;
#endif
      } else {
        serve_pos += n;
        serve_chunk += take;
      }
    }
#ifdef SG_V4_DDR
    else if (ddr) {
      ddr_idle = true;
    }
#endif
#endif
  } else {
    const int ch_act = (h_active <= 0 || h_active > SG_H) ? SG_CH : (h_active + SG_C - 1) / SG_C;
#ifdef SG_V3_ENS
    const ap_uint<20> nroi = (ap_uint<20>)n_neurons / SG_ENS_K;           // whole ROIs only in the ensemble modes
    const int n_run = ens_mode != 0 ? (int)(nroi * SG_ENS_K) : n_neurons;
    const int nx = ens_mode != 0 ? (int)nroi : n_neurons, ny = ens_mode == 2 ? (int)nroi : n_neurons;
    SG_FRAME(in, out, n_start, n_run, nx, ny, arg, ch_act, ens_mode, 0);
#else
#ifdef SG_V4_READOUT
    const int ro = io.ro_mode & 7;
    SG_FRAME(in, out, n_start, n_neurons, n_neurons, (ro & 4) ? 0 : n_neurons, arg, ch_act, 0, ro);
    io.ro_vld = (ro & 1) != 0;
#else
    SG_FRAME(in, out, n_start, n_neurons, n_neurons, n_neurons, arg, ch_act, 0, 0);
#endif
#endif
    ++frames_run;
  }
#ifdef SG_V4_READOUT
  if (io.ro_vld) {
    ap_uint<4> dec = 0;
    for (int r = 0; r < 4; ++r) {
#pragma HLS UNROLL
      io.ro_sum[r] = (ap_int<64>)ro_acc[r];
      dec[r] = ro_acc[r] > 0;
    }
    io.ro_dec = ((ap_uint<32>)frames_run << 8) | (ap_uint<32>)dec;
  }
#endif
#ifdef SG_V4_SERVE
  io.done = serve_done;
#endif
#ifdef SG_V4_DDR
  io.late = ddr_late;
#endif
  *status = frames_run;
}

// The dispatcher without the v4 registers (stream variant, earlier builds).
template <class IN, class OUT>
static void sg_dispatch(IN &in, OUT &out, const ap_int<64> *payload, const sg_nmap_t *nmap, int cmd, int arg,
                        int n_neurons, int h_active, ap_uint<32> *status, int n_start = 0, int ens_mode = 0) {
#pragma HLS INLINE
  sg_io_t io;
  sg_dispatch(in, out, payload, nmap, cmd, arg, n_neurons, h_active, status, n_start, ens_mode, io);
}
