// Shared core of the SpikGRU kernels: on-chip state, weight banks, the four commands and the frame loop.
// Included by exactly one top file per build:
//   hls/src/spikgru_top.cpp   m_axi + s_axilite (x[], y[] in memory)            -> spikgru_top
//   hls/src/spikgru_axis.cpp  AXI4-Stream in/out + s_axilite (for an AXI DMA)   -> spikgru_axis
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
//   SG_SET_BANKMAP   bank_map[n] <- nmap[n] bits 1:0 for n < n_neurons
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
#include "spikgru_core.h"
#include <ap_int.h>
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
SG_STATE_LINKAGE ap_uint<2> bank_map[SG_NMAX];          // per-neuron bank (BRAM)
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

template <class IN, class OUT>
static void run_frame(IN &in, OUT &out, int n_neurons, int global_bank, int ch_act) {
  sg::h_t h_cur[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_cur complete
  sg::acc_t acc[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc complete
  ap_uint<2> bank = 0;
  sg::x_t xv = 0;
  int n = 0, c = 0;
LOOP_NC:
  for (int k = 0; k < n_neurons * ch_act; ++k) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=h_mem inter false
    if (c == 0) {
#ifdef SG_GLOBAL_BANK
      bank = (ap_uint<2>)global_bank;
#else
      bank = bank_map[n];
#endif
      xv = sg_read(in, n);
      unpack(h_mem[n], h_cur);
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
      h_mem[n] = pack(h_new);
      sg_write(out, n, yv, n == n_neurons - 1);
      ++n;
      c = 0;
    } else {
      ++c;
    }
  }
}

// The frame call is a hook: spikgru_top.cpp wraps the frame loop in a dataflow region with burst reader and writer
// (#define SG_FRAME before including this header); by default it is the frame loop itself.
#ifndef SG_FRAME
#define SG_FRAME run_frame
#endif

// The body of both top functions (storage directives and command dispatch); inlined into the top.
template <class IN, class OUT>
static void sg_dispatch(IN &in, OUT &out, const ap_int<64> *payload, const ap_uint<8> *nmap, int cmd, int arg,
                        int n_neurons, int h_active, ap_uint<32> *status) {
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
  if (cmd == SG_LOAD_BANK) {
    load_bank(payload, arg);
  } else if (cmd == SG_RESET_STATE) {
  RESET:
    for (int n = 0; n < n_neurons; ++n) {
#pragma HLS PIPELINE II=1
      if (nmap[n][7]) h_mem[n] = 0;
    }
  } else if (cmd == SG_SET_BANKMAP) {
  BANKMAP:
    for (int n = 0; n < n_neurons; ++n) {
#pragma HLS PIPELINE II=1
      bank_map[n] = nmap[n].range(1, 0);
    }
  } else {
    const int ch_act = (h_active <= 0 || h_active > SG_H) ? SG_CH : (h_active + SG_C - 1) / SG_C;
    SG_FRAME(in, out, n_neurons, arg, ch_act);
    ++frames_run;
  }
  *status = frames_run;
}
