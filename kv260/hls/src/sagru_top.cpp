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
                     int ens_mode, int ro);
#define SG_FRAME sg_frame
#define SG_AT(p, words) ((p) + (words))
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
                     int ens_mode, int ro) {
#pragma HLS DATAFLOW
  sg_wstream_t xs("xs"), ys("ys");
#pragma HLS STREAM variable=xs depth=32
#pragma HLS STREAM variable=ys depth=32
  sg_read_x(x, xs, nx);
  run_frame(xs, ys, n_start, n_neurons, global_bank, ch_act, ens_mode, ro);
  sg_write_y(ys, y, ny);
}

// Register map: the v2 registers keep their offsets; n_start and ens_mode (kernel v3 flags) are appended after status.
// SG_BUILD_ID=<32-bit value> (every bitstream from the GPU run on): adds the output register build_id, written by
// every call, and keeps the ens_mode register in the map even without SG_V3_ENS (then it is ignored), so that the
// offsets are the same in every build: n_start 0x70, ens_mode 0x78, build_id 0x80. Command SG_NOP (4) does nothing
// else, so a host can read the ID before it touches any state.
// Kernel v4 registers follow in this order: released, chunk_n, clk_auto, done (SG_V4_SERVE; plus the output port
// want_fast), then ro_mode, ro_dec, ro_sum0..3 (SG_V4_READOUT). The offsets are in the generated driver header and
// in sw/board/sagru_host2.cpp. SG_V4_DDR appends st_r, st_w (address registers of the DDR state buffer), ddr_mode
// and late.
void sagru_top(const sg_word_t *x, sg_word_t *y, const ap_int<64> *payload, const sg_nmap_t *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status
#ifdef SG_V3_OFFSET
                 , int n_start
#endif
#if defined(SG_V3_ENS) || defined(SG_BUILD_ID)
                 , int ens_mode
#endif
#ifdef SG_BUILD_ID
                 , ap_uint<32> *build_id
#endif
#ifdef SG_V4_SERVE
                 , ap_uint<32> released, int chunk_n, int clk_auto, ap_uint<32> *done, volatile ap_uint<1> *want_fast
#endif
#ifdef SG_V4_READOUT
                 , int ro_mode, ap_uint<32> *ro_dec, ap_int<64> *ro_sum0, ap_int<64> *ro_sum1, ap_int<64> *ro_sum2, ap_int<64> *ro_sum3
#endif
#ifdef SG_V4_DDR
                 , const sg_word_t *st_r, sg_word_t *st_w, int ddr_mode, ap_uint<32> *late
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
#if defined(SG_V3_ENS) || defined(SG_BUILD_ID)
#pragma HLS INTERFACE s_axilite port=ens_mode
#endif
#ifdef SG_BUILD_ID
#pragma HLS INTERFACE s_axilite port=build_id
#endif
#ifdef SG_V4_SERVE
#pragma HLS INTERFACE s_axilite port=released
#pragma HLS INTERFACE s_axilite port=chunk_n
#pragma HLS INTERFACE s_axilite port=clk_auto
#pragma HLS INTERFACE s_axilite port=done
#pragma HLS INTERFACE ap_none port=want_fast
#endif
#ifdef SG_V4_READOUT
#pragma HLS INTERFACE s_axilite port=ro_mode
#pragma HLS INTERFACE s_axilite port=ro_dec
#pragma HLS INTERFACE s_axilite port=ro_sum0
#pragma HLS INTERFACE s_axilite port=ro_sum1
#pragma HLS INTERFACE s_axilite port=ro_sum2
#pragma HLS INTERFACE s_axilite port=ro_sum3
#endif
#ifdef SG_V4_DDR
// the DDR state buffer: one bus (read and write channels), two address registers that the host sets to the same value
#pragma HLS INTERFACE m_axi port=st_r offset=slave bundle=gmem3 depth=64
#pragma HLS INTERFACE m_axi port=st_w offset=slave bundle=gmem3 depth=64
#pragma HLS INTERFACE s_axilite port=ddr_mode
#pragma HLS INTERFACE s_axilite port=late
#endif
#pragma HLS INTERFACE s_axilite port=return
#ifndef SG_V3_OFFSET
  const int n_start = 0;
#endif
#if !defined(SG_V3_ENS) && !defined(SG_BUILD_ID)
  const int ens_mode = 0;
#endif
#ifdef SG_BUILD_ID
  *build_id = (ap_uint<32>)SG_BUILD_ID;
#endif
  sg_io_t io;
#ifdef SG_V4_SERVE
  io.released = released;
  io.chunk_n = chunk_n;
  // The clock gate must see the request before anything else happens, and must see it dropped only after the
  // last bus response of this call: first and last statement of the function (the port is volatile, so both
  // writes are kept).
#ifdef SG_V4_DDR
  const bool sg_house = ddr_mode != 0 && (ddr_dirty || !ddr_have);      // a housekeeping call also needs the fast clock
#else
  const bool sg_house = false;
#endif
  *want_fast = (ap_uint<1>)((cmd != SG_SERVE || released != serve_done || clk_auto == 0 || sg_house) ? 1 : 0);
#endif
#ifdef SG_V4_READOUT
  io.ro_mode = ro_mode;
#endif
#ifdef SG_V4_DDR
  io.ddr_mode = ddr_mode;
  sg_dispatch(x, y, payload, nmap, cmd, arg, n_neurons, h_active, status, n_start, ens_mode, io, st_r, st_w);
  *late = io.late;
#else
  sg_dispatch(x, y, payload, nmap, cmd, arg, n_neurons, h_active, status, n_start, ens_mode, io);
#endif
#ifdef SG_V4_READOUT
  if (io.ro_vld) {
    *ro_dec = io.ro_dec;
    *ro_sum0 = io.ro_sum[0];
    *ro_sum1 = io.ro_sum[1];
    *ro_sum2 = io.ro_sum[2];
    *ro_sum3 = io.ro_sum[3];
  }
#endif
#ifdef SG_V4_SERVE
  *done = io.done;
  *want_fast = (ap_uint<1>)(clk_auto == 0 ? 1 : 0);
#endif
}
