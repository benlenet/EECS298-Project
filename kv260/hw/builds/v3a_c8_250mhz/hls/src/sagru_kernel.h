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

enum { SG_RUN_FRAME = 0, SG_LOAD_BANK = 1, SG_RESET_STATE = 2, SG_SET_BANKMAP = 3 };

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
static void run_frame(IN &in, OUT &out, int n_start, int n_neurons, int global_bank, int ch_act, int ens_mode) {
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
      sg_write(out, n, yv, last);
#endif
      ++n;
      ++addr;
      c = 0;
    } else {
      ++c;
    }
  }
}

// The frame call is a hook: sagru_top.cpp wraps the frame loop in a dataflow region with burst reader and writer
// (#define SG_FRAME before including this header); by default it is the frame loop itself. nx / ny: number of x
// values read and y values written (they differ from n_neurons only in the ensemble modes).
template <class IN, class OUT>
static void run_frame_plain(IN &in, OUT &out, int n_start, int n_neurons, int, int, int global_bank, int ch_act, int ens_mode) {
#pragma HLS INLINE
  run_frame(in, out, n_start, n_neurons, global_bank, ch_act, ens_mode);
}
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

// The body of both top functions (storage directives and command dispatch); inlined into the top.
// n_start and ens_mode are 0 in builds without SG_V3_OFFSET / SG_V3_ENS.
template <class IN, class OUT>
static void sg_dispatch(IN &in, OUT &out, const ap_int<64> *payload, const sg_nmap_t *nmap, int cmd, int arg,
                        int n_neurons, int h_active, ap_uint<32> *status, int n_start = 0, int ens_mode = 0) {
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
#pragma HLS BIND_STORAGE variable=ens_hist type=ram_s2p impl=bram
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
  } else {
    const int ch_act = (h_active <= 0 || h_active > SG_H) ? SG_CH : (h_active + SG_C - 1) / SG_C;
#ifdef SG_V3_ENS
    const ap_uint<20> nroi = (ap_uint<20>)n_neurons / SG_ENS_K;           // whole ROIs only in the ensemble modes
    const int n_run = ens_mode != 0 ? (int)(nroi * SG_ENS_K) : n_neurons;
    const int nx = ens_mode != 0 ? (int)nroi : n_neurons, ny = ens_mode == 2 ? (int)nroi : n_neurons;
    SG_FRAME(in, out, n_start, n_run, nx, ny, arg, ch_act, ens_mode);
#else
    SG_FRAME(in, out, n_start, n_neurons, n_neurons, n_neurons, arg, ch_act, 0);
#endif
    ++frames_run;
  }
  *status = frames_run;
}
