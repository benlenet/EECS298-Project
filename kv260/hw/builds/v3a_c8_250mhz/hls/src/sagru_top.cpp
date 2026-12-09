// SA-GRU kernel, memory-mapped variant: x[] and y[] in DDR through m_axi, control through s_axilite.
// The core (state, weight banks, commands, frame loop, dependence argument) is in sagru_kernel.h and shared with
// the AXI4-Stream variant sagru_axis.cpp. Bit-exact with ref/fixed_gru.py: hls/tb/tb_top.cpp against ref/golden.
//
// x and y are arrays of 128-bit words, 8 neurons per word: neuron 8w + l in bits 16l+15 : 16l of word w. On a
// little-endian host this is the same layout as a plain int16 / uint16 array. Both buffers must be 16-byte aligned
// and hold ceil(n/8)*8 entries; in the last word of y the lanes past neuron n-1 are written as zero.
//
// RUN_FRAME runs as a three-stage dataflow region: a burst reader (x words into a FIFO), the frame loop of
// sagru_kernel.h, and a burst writer (FIFO into y words). An earlier version read x[n] and wrote y[n] as single
// 16-bit accesses inside the frame loop; HLS could not turn them into bursts (HLS 214-232), and on the KV260 the
// frame took 32 cycles per neuron instead of 4 (results/board_bench_250mhz_busy.csv, EXPERIMENTS.md 2026-11-29).
#include <hls_stream.h>
#include "sagru_core.h"

typedef ap_uint<128> sg_word_t;
typedef hls::stream<sg_word_t> sg_wstream_t;

// Frame-loop adapters (called once per neuron, in neuron order, starting at neuron 0 in every frame).
static inline sg::x_t sg_read(sg_wstream_t &s, int n) {
#pragma HLS INLINE
  static sg_word_t cur;
  if ((n & 7) == 0) cur = s.read();
  return (sg::x_t)(ap_int<16>)(ap_uint<16>)(cur >> (16 * (n & 7)));
}

static inline void sg_write(sg_wstream_t &s, int n, sg::y_t v, bool last) {
#pragma HLS INLINE
  static sg_word_t acc;
  const int l = n & 7;
  sg_word_t a = (l == 0) ? (sg_word_t)0 : acc;
  a.range(16 * l + 15, 16 * l) = (ap_uint<16>)v;
  acc = a;
  if (l == 7 || last) s.write(a);   // ceil(n_neurons / 8) words per frame
}

static void sg_frame(const sg_word_t *x, sg_word_t *y, int n_start, int n_neurons, int nx, int ny, int global_bank, int ch_act,
                     int ens_mode);
#define SG_FRAME sg_frame
#include "sagru_kernel.h"

static void sg_read_x(const sg_word_t *x, sg_wstream_t &xs, int nx) {
READ_X:
  for (int w = 0; w < (nx + 7) / 8; ++w) {
#pragma HLS PIPELINE II=1
    xs.write(x[w]);
  }
}

static void sg_write_y(sg_wstream_t &ys, sg_word_t *y, int ny) {
WRITE_Y:
  for (int w = 0; w < (ny + 7) / 8; ++w) {
#pragma HLS PIPELINE II=1
    y[w] = ys.read();
  }
}

// The reader moves ceil(nx / 8) words and the frame loop consumes exactly those; the frame loop emits ceil(ny / 8)
// words and the writer moves exactly those (nx = ny = n_neurons except in the ensemble modes, where the dispatcher
// sets them to the ROI count), so the FIFOs drain and the region cannot deadlock.
static void sg_frame(const sg_word_t *x, sg_word_t *y, int n_start, int n_neurons, int nx, int ny, int global_bank, int ch_act,
                     int ens_mode) {
#pragma HLS DATAFLOW
  sg_wstream_t xs("xs"), ys("ys");
#pragma HLS STREAM variable=xs depth=32
#pragma HLS STREAM variable=ys depth=32
  sg_read_x(x, xs, nx);
  run_frame(xs, ys, n_start, n_neurons, global_bank, ch_act, ens_mode);
  sg_write_y(ys, y, ny);
}

// Register map: the v2 registers keep their offsets; n_start and ens_mode (kernel v3 flags) are appended after status.
void sagru_top(const sg_word_t *x, sg_word_t *y, const ap_int<64> *payload, const sg_nmap_t *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status
#ifdef SG_V3_OFFSET
                 , int n_start
#endif
#ifdef SG_V3_ENS
                 , int ens_mode
#endif
                 ) {
#pragma HLS INTERFACE m_axi port=x offset=slave bundle=gmem0 depth=8
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=gmem1 depth=8
#pragma HLS INTERFACE m_axi port=payload offset=slave bundle=gmem2 depth=4096
#ifdef SG_V3_WIDEMAP
#pragma HLS INTERFACE m_axi port=nmap offset=slave bundle=gmem0 depth=4
#else
#pragma HLS INTERFACE m_axi port=nmap offset=slave bundle=gmem2 depth=64
#endif
#pragma HLS INTERFACE s_axilite port=cmd
#pragma HLS INTERFACE s_axilite port=arg
#pragma HLS INTERFACE s_axilite port=n_neurons
#pragma HLS INTERFACE s_axilite port=h_active
#pragma HLS INTERFACE s_axilite port=status
#ifdef SG_V3_OFFSET
#pragma HLS INTERFACE s_axilite port=n_start
#endif
#ifdef SG_V3_ENS
#pragma HLS INTERFACE s_axilite port=ens_mode
#endif
#pragma HLS INTERFACE s_axilite port=return
#ifndef SG_V3_OFFSET
  const int n_start = 0;
#endif
#ifndef SG_V3_ENS
  const int ens_mode = 0;
#endif
  sg_dispatch(x, y, payload, nmap, cmd, arg, n_neurons, h_active, status, n_start, ens_mode);
}
