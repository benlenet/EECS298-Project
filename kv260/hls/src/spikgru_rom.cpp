// SpikGRU kernel K1-ROM (weights compiled in as constants; superseded by spikgru_top.cpp, kept as the first
// verified reference): one flattened pipelined loop over (neuron, column chunk), interleaving neurons
// to break the recurrence. Per-neuron bank selection (L0) through ctrl[]; reset through a ctrl bit.
//
// Frame call: for n < n_neurons, x[n] is the newest sample of neuron n and y[n] its output rate
// (intended to be bit-exact with ref/fixed_gru.py; NOT verified, C-sim has not run). ctrl[n] low bits = bank, bit 7 = reset.
//
// Dependence argument for h_mem (inter-iteration dependence):
//   each neuron index n is read exactly once (chunk c == 0) and written exactly once (c == CH - 1) in one
//   call, at iterations (n*CH) and (n*CH + CH - 1). Iterations of different neurons touch different addresses,
//   and the same neuron is next accessed only in the next call, after this call has finished. There is
//   therefore no true inter-iteration dependence on h_mem. Test: hls/tb/tb_spikgru.cpp runs N = 1 (repeated
//   frames), N = 2 and all 24 golden neurons, comparing every frame with the golden vectors (not run yet).
#include "spikgru_core.h"
#include <ap_int.h>
#ifndef SG_NMAX
#define SG_NMAX 64            // neurons per call in this build; the analytic model uses larger values
#endif
#ifndef SG_C
#define SG_C 4                // recurrent columns per cycle
#endif
#define SG_CH ((SG_H + SG_C - 1) / SG_C)

using namespace sg;

// Packed hidden state, one word per neuron: H x HW bits (URAM in synthesis).
ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];

static void unpack(const ap_uint<SG_H * SG_HW> &w, h_t h[SG_H]) {
#pragma HLS INLINE
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    h[i] = (h_t)w.range((i + 1) * SG_HW - 1, i * SG_HW);
  }
}

static ap_uint<SG_H * SG_HW> pack(const h_t h[SG_H]) {
#pragma HLS INLINE
  ap_uint<SG_H * SG_HW> w = 0;
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    w.range((i + 1) * SG_HW - 1, i * SG_HW) = (ap_uint<SG_HW>)h[i].range(SG_HW - 1, 0);
  }
  return w;
}

// Process one frame. `frame_cycles` is for the status register.
void spikgru_frame(const ap_int<16> *x, ap_uint<16> *y, const ap_uint<8> *ctrl, int n_neurons, bool reset_all) {
#pragma HLS INTERFACE m_axi port=x offset=slave bundle=gmem0 depth=64
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=gmem1 depth=64
#pragma HLS INTERFACE m_axi port=ctrl offset=slave bundle=gmem2 depth=64
#pragma HLS INTERFACE s_axilite port=n_neurons
#pragma HLS INTERFACE s_axilite port=reset_all
#pragma HLS INTERFACE s_axilite port=return
  static h_t h_cur[SG_H];                         // current neuron's state (partitioned registers)
#pragma HLS ARRAY_PARTITION variable=h_cur complete
  static acc_t acc[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc complete
  static w_t Wh_local[SG_C][3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=Wh_local complete dim=0
  ap_uint<2> bank = 0;
  x_t xv = 0;
  int n = 0, c = 0;
LOOP_NC:
  for (int k = 0; k < n_neurons * SG_CH; ++k) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=h_mem inter false
    if (c == 0) {
      const ap_uint<8> ct = ctrl[n];
      bank = ct.range(1, 0);
      xv = (x_t)x[n];
      const ap_uint<SG_H * SG_HW> w = (ct[7] || reset_all) ? (ap_uint<SG_H * SG_HW>)0 : h_mem[n];
      unpack(w, h_cur);
      for (int g = 0; g < 3 * SG_H; ++g) {
#pragma HLS UNROLL
        acc[g] = 0;
      }
    }
    for (int j = 0; j < SG_C; ++j) {
#pragma HLS UNROLL
      const int col = c * SG_C + j;
      if (col < SG_H) {
        const h_t hj = h_cur[col];
        for (int g = 0; g < 3 * SG_H; ++g) {
#pragma HLS UNROLL
          acc[g] += (wide_t)SG_WH[bank][g * SG_H + col] * (wide_t)hj;          // exact; shift (SG_SH_HH) is 0 in this build
        }
      }
    }
    if (c == SG_CH - 1) {
      h_t h_new[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_new complete
      y_t yv;
      sg_update(SG_WI[bank], SG_B[bank], SG_BHN[bank], SG_WO[bank], SG_BO[bank], acc, xv, h_cur, h_new, yv);
      h_mem[n] = pack(h_new);
      y[n] = yv;
      ++n;
      c = 0;
    } else {
      ++c;
    }
  }
}
