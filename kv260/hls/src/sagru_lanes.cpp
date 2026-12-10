// SA-GRU kernel, lane variant (GPU run G2): one neuron per cycle from two lanes of 8 recurrent columns per cycle.
//
// The shared-datapath kernel (sagru_top.cpp + sagru_kernel.h) gets faster by widening one datapath: more
// multipliers around one state memory and one set of weight memories. This variant instead puts two complete,
// independent copies of the C = 8 datapath side by side:
//   - neuron address a belongs to lane a & 1, at lane address a >> 1;
//   - each lane has its own state memory (half the URAM), its own bank map, its own copy of every weight memory
//     (each multiplier keeps its weight for all banks in a small local LUT memory, looked up with the bank ID that
//     travels down the pipeline with the neuron) and its own multipliers;
//   - the lanes are linked only through FIFOs: a splitter hands the input samples to the lanes in turn, a merger
//     takes the outputs back in neuron order. No other signal crosses between lanes during a frame.
// The recurrent sum of a chunk is written as a chain (product + running sum, term by term) so that the tools can map
// it onto multiply-add DSP blocks in a column (SG_CHAIN; without it the sum is a balanced tree as in the shared kernel).
// Each lane is meant to be placed in its own Pblock (hw/vivado/create_bd.tcl, lanes=1).
//
// Interface and register map: identical to the memory-mapped kernel built with SG_V3_OFFSET + SG_V3_WIDEMAP +
// SG_BUILD_ID (commands RUN_FRAME, LOAD_BANK, RESET_STATE, SET_BANKMAP, SG_NOP; registers n_start 0x70, ens_mode 0x78
// (ignored), build_id 0x80), so the same host programs and the same testbench drive it. Not in this variant: the
// ensemble modes, the doorbell mode, the fused readout, the global-bank option.
// Bit-exact with ref/fixed_gru.py: hls/tb/tb_top.cpp against ref/golden (cfg 0 to 3).
#include <hls_stream.h>
#include <ap_int.h>
#include "sagru_core.h"

#ifndef SG_LANES
#define SG_LANES 2
#endif
#if SG_LANES != 2
#error "this file implements two lanes"
#endif
#if defined(SG_CHAIN) && (SG_H % SG_C) != 0
#error "SG_CHAIN needs a column count that divides SG_H"
#endif
#if !(defined(SG_V3_OFFSET) && defined(SG_V3_WIDEMAP) && defined(SG_BUILD_ID))
#error "the lane kernel is built with SG_V3_OFFSET, SG_V3_WIDEMAP and SG_BUILD_ID"
#endif
#ifndef SG_NMAX
#define SG_NMAX 64
#endif
#ifndef SG_C
#define SG_C 8                // recurrent columns per cycle in each lane
#endif
#if SG_NBANK > 4
#define SG_BANKBITS 3
#else
#define SG_BANKBITS 2
#endif
#define SG_LN ((SG_NMAX + 1) / 2)                     // neurons per lane
#define SG_CH ((SG_H + SG_C - 1) / SG_C)
#define SG_NWI (3 * SG_H * SG_D)
#define SG_NWH (3 * SG_H * SG_H)
#define SG_PAYLOAD (SG_NWI + SG_NWH + 3 * SG_H + SG_H + SG_H + 1)

typedef ap_uint<128> sg_word_t;                       // 8 samples per bus word
typedef ap_uint<128> sg_nmap_t;                       // 16 map bytes per bus word
typedef ap_uint<SG_BANKBITS> sg_bank_t;
typedef hls::stream<sg_word_t> sg_wstream_t;
typedef hls::stream<sg::x_t> sg_xstream_t;
typedef hls::stream<sg::y_t> sg_ystream_t;

enum { SG_RUN_FRAME = 0, SG_LOAD_BANK = 1, SG_RESET_STATE = 2, SG_SET_BANKMAP = 3, SG_NOP = 4 };

// Persistent state, one copy per lane (first index). The testbench reads h_mem_l for its state check.
#ifdef SG_COSIM
#define SG_STATE_LINKAGE static
#else
#define SG_STATE_LINKAGE
#endif
SG_STATE_LINKAGE ap_uint<SG_H * SG_HW> h_mem_l[SG_LANES][SG_LN];
SG_STATE_LINKAGE sg_bank_t bank_map_l[SG_LANES][SG_LN];
static sg::w_t Wi_l[SG_LANES][SG_NBANK][SG_NWI];
static sg::b_t B_l[SG_LANES][SG_NBANK][3 * SG_H];
static sg::b_t BHN_l[SG_LANES][SG_NBANK][SG_H];
static sg::w_t WO_l[SG_LANES][SG_NBANK][SG_H];
static sg::b_t BO_l[SG_LANES][SG_NBANK];
static sg::w_t Wh_l[SG_LANES][3 * SG_H][SG_NBANK * SG_H];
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

// LOAD_BANK: one pass over the payload; every word goes into both lanes' copies.
static void load_bank(const ap_int<64> *payload, int k) {
  int p = 0;
LOAD_WI:
  for (int i = 0; i < SG_NWI; ++i) {
#pragma HLS PIPELINE II=1
    const sg::w_t v = (sg::w_t)payload[p++];
    Wi_l[0][k][i] = v;
    Wi_l[1][k][i] = v;
  }
LOAD_WH_R:
  for (int g = 0; g < 3 * SG_H; ++g) {
  LOAD_WH_C:
    for (int j = 0; j < SG_H; ++j) {
#pragma HLS PIPELINE II=1
      const sg::w_t v = (sg::w_t)payload[p++];
      Wh_l[0][g][k * SG_H + j] = v;
      Wh_l[1][g][k * SG_H + j] = v;
    }
  }
LOAD_B:
  for (int i = 0; i < 3 * SG_H; ++i) {
#pragma HLS PIPELINE II=1
    const sg::b_t v = (sg::b_t)payload[p++];
    B_l[0][k][i] = v;
    B_l[1][k][i] = v;
  }
LOAD_BHN:
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS PIPELINE II=1
    const sg::b_t v = (sg::b_t)payload[p++];
    BHN_l[0][k][i] = v;
    BHN_l[1][k][i] = v;
  }
LOAD_WO:
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS PIPELINE II=1
    const sg::w_t v = (sg::w_t)payload[p++];
    WO_l[0][k][i] = v;
    WO_l[1][k][i] = v;
  }
  BO_l[0][k] = (sg::b_t)payload[p];
  BO_l[1][k] = (sg::b_t)payload[p];
}

// One lane: n neurons at lane addresses a0, a0 + 1, ... Inputs in order from xs, outputs in order to ys.
// Dependence argument for h_mem_l (as in sagru_kernel.h): inside a call every lane address is read once (first
// chunk of its neuron) and written once (last chunk of the same neuron); different neurons use different addresses.
template <int L>
static void lane_frame(sg_xstream_t &xs, sg_ystream_t &ys, int a0, int n, int ch_act) {
  sg::h_t h_cur[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_cur complete
  sg::acc_t acc[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc complete
#ifdef SG_CHAIN
#pragma HLS EXPRESSION_BALANCE off
#endif
  sg_bank_t bank = 0;
  sg::x_t xv = 0;
  int c = 0;
  int addr = a0;
LANE_NC:
  for (int k = 0; k < n * ch_act; ++k) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=h_mem_l inter false
    if (c == 0) {
      bank = bank_map_l[L][addr];
      xv = xs.read();
      unpack(h_mem_l[L][addr], h_cur);
    }
    sg::acc_t acc_now[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=acc_now complete
    for (int g = 0; g < 3 * SG_H; ++g) {
#pragma HLS UNROLL
#ifdef SG_CHAIN
      // a chain: every term is one multiply-add on the running sum of the terms before it
      ap_int<2 * SG_WW + 5> p = 0;
      for (int j = 0; j < SG_C; ++j) {
#pragma HLS UNROLL
        const int col = c * SG_C + j;                  // column j of the chunk: its own slice of the weight memory
        p = p + Wh_l[L][g][bank * SG_H + col] * h_cur[col];
      }
#else
      sg::wide_t p = 0;
      for (int j = 0; j < SG_C; ++j) {
#pragma HLS UNROLL
        const int col = c * SG_C + j;
        if (col < SG_H) p += (sg::wide_t)Wh_l[L][g][bank * SG_H + col] * (sg::wide_t)h_cur[col];
      }
#endif
      const sg::acc_t prev = (c == 0) ? (sg::acc_t)0 : acc[g];
      acc_now[g] = prev + (sg::acc_t)p;
      acc[g] = acc_now[g];
    }
    if (c == ch_act - 1) {
      sg::h_t h_new[SG_H];
#pragma HLS ARRAY_PARTITION variable=h_new complete
      sg::y_t yv;
      sg::sg_update(Wi_l[L][bank], B_l[L][bank], BHN_l[L][bank], WO_l[L][bank], BO_l[L][bank], acc_now, xv, h_cur, h_new, yv);
      h_mem_l[L][addr] = pack(h_new);
      ys.write(yv);
      ++addr;
      c = 0;
    } else {
      ++c;
    }
  }
}

static void sg_read_x(const sg_word_t *x, sg_wstream_t &xw, int n) {
READ_X:
  for (int w = 0; w < (n + 7) / 8; ++w) {
#pragma HLS PIPELINE II=1
    xw.write(x[w]);
  }
}

// Sample i of the call belongs to neuron address n_start + i: even addresses to lane 0, odd ones to lane 1.
static void sg_split(sg_wstream_t &xw, sg_xstream_t &x0, sg_xstream_t &x1, int n_start, int n) {
  sg_word_t cur = 0;
SPLIT:
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
    if ((i & 7) == 0) cur = xw.read();
    const sg::x_t v = (sg::x_t)(ap_int<16>)(ap_uint<16>)(cur >> (16 * (i & 7)));
    if (((n_start + i) & 1) == 0) x0.write(v); else x1.write(v);
  }
}

// Outputs back in neuron order, packed 8 to a bus word; the lanes of the last word past neuron n - 1 are zero.
static void sg_merge(sg_ystream_t &y0, sg_ystream_t &y1, sg_wstream_t &yw, int n_start, int n) {
  sg_word_t acc = 0;
MERGE:
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
    sg::y_t v;
    if (((n_start + i) & 1) == 0) v = y0.read(); else v = y1.read();
    const int l = i & 7;
    sg_word_t a = (l == 0) ? (sg_word_t)0 : acc;
    a.range(16 * l + 15, 16 * l) = (ap_uint<16>)v;
    acc = a;
    if (l == 7 || i == n - 1) yw.write(a);
  }
}

static void sg_write_y(sg_wstream_t &yw, sg_word_t *y, int n) {
WRITE_Y:
  for (int w = 0; w < (n + 7) / 8; ++w) {
#pragma HLS PIPELINE II=1
    y[w] = yw.read();
  }
}

// RUN_FRAME: reader -> splitter -> two lanes -> merger -> writer. Every stage moves exactly the samples it is given
// (n in, n0 + n1 = n through the lanes, n out), so the FIFOs drain and the region cannot deadlock.
static void lanes_frame(const sg_word_t *x, sg_word_t *y, int n_start, int n, int a0, int n0, int a1, int n1, int ch_act) {
#pragma HLS DATAFLOW
  sg_wstream_t xw("xw"), yw("yw");
#pragma HLS STREAM variable=xw depth=32
#pragma HLS STREAM variable=yw depth=32
  sg_xstream_t x0("x0"), x1("x1");
#pragma HLS STREAM variable=x0 depth=16
#pragma HLS STREAM variable=x1 depth=16
  sg_ystream_t y0("y0"), y1("y1");
#pragma HLS STREAM variable=y0 depth=16
#pragma HLS STREAM variable=y1 depth=16
  sg_read_x(x, xw, n);
  sg_split(xw, x0, x1, n_start, n);
  lane_frame<0>(x0, y0, a0, n0, ch_act);
  lane_frame<1>(x1, y1, a1, n1, ch_act);
  sg_merge(y0, y1, yw, n_start, n);
  sg_write_y(yw, y, n);
}

// SET_BANKMAP / RESET_STATE: 16 map bytes per bus word, one neuron per cycle.
static void sg_map_read(const sg_nmap_t *nmap, hls::stream<sg_nmap_t> &ms, int n) {
MAP_READ:
  for (int w = 0; w < (n + 15) / 16; ++w) {
#pragma HLS PIPELINE II=1
    ms.write(nmap[w]);
  }
}

static void sg_map_apply(hls::stream<sg_nmap_t> &ms, int n_start, int n, bool reset) {
  sg_nmap_t cur = 0;
  ap_uint<20> a = (ap_uint<20>)n_start;
MAP_APPLY:
  for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
    if ((i & 15) == 0) cur = ms.read();
    const ap_uint<8> m = (ap_uint<8>)(cur >> (8 * (i & 15)));
    const ap_uint<1> lane = a[0];
    const ap_uint<19> la = a >> 1;
    if (reset) {
      if (m[7]) h_mem_l[lane][la] = 0;
    } else {
      bank_map_l[lane][la] = m.range(SG_BANKBITS - 1, 0);
    }
    ++a;
  }
}

static void sg_map(const sg_nmap_t *nmap, int n_start, int n, bool reset) {
#pragma HLS DATAFLOW
  hls::stream<sg_nmap_t> ms("ms");
#pragma HLS STREAM variable=ms depth=16
  sg_map_read(nmap, ms, n);
  sg_map_apply(ms, n_start, n, reset);
}

void sagru_top(const sg_word_t *x, sg_word_t *y, const ap_int<64> *payload, const sg_nmap_t *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status, int n_start, int ens_mode,
                 ap_uint<32> *build_id) {
#pragma HLS INTERFACE m_axi port=x offset=slave bundle=gmem0 depth=8
#pragma HLS INTERFACE m_axi port=y offset=slave bundle=gmem1 depth=8
#pragma HLS INTERFACE m_axi port=payload offset=slave bundle=gmem2 depth=4096
#pragma HLS INTERFACE m_axi port=nmap offset=slave bundle=gmem0 depth=4
#pragma HLS INTERFACE s_axilite port=cmd
#pragma HLS INTERFACE s_axilite port=arg
#pragma HLS INTERFACE s_axilite port=n_neurons
#pragma HLS INTERFACE s_axilite port=h_active
#pragma HLS INTERFACE s_axilite port=status
#pragma HLS INTERFACE s_axilite port=n_start
#pragma HLS INTERFACE s_axilite port=ens_mode
#pragma HLS INTERFACE s_axilite port=build_id
#pragma HLS INTERFACE s_axilite port=return
#pragma HLS ARRAY_PARTITION variable=h_mem_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=bank_map_l complete dim=1
#pragma HLS BIND_STORAGE variable=h_mem_l type=ram_2p impl=uram
#pragma HLS ARRAY_PARTITION variable=Wi_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=Wi_l complete dim=3
#pragma HLS ARRAY_PARTITION variable=B_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=B_l complete dim=3
#pragma HLS ARRAY_PARTITION variable=BHN_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=BHN_l complete dim=3
#pragma HLS ARRAY_PARTITION variable=WO_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=WO_l complete dim=3
#pragma HLS ARRAY_PARTITION variable=BO_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=Wh_l complete dim=1
#pragma HLS ARRAY_PARTITION variable=Wh_l complete dim=2
#pragma HLS ARRAY_PARTITION variable=Wh_l cyclic factor=SG_C dim=3
#pragma HLS BIND_STORAGE variable=Wh_l type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=Wi_l type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=B_l type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=BHN_l type=ram_1p impl=lutram
#pragma HLS BIND_STORAGE variable=WO_l type=ram_1p impl=lutram
  *build_id = (ap_uint<32>)SG_BUILD_ID;
  if (cmd == SG_LOAD_BANK) {
    load_bank(payload, arg);
  } else if (cmd == SG_RESET_STATE || cmd == SG_SET_BANKMAP) {
    sg_map(nmap, n_start, n_neurons, cmd == SG_RESET_STATE);
  } else if (cmd == SG_NOP) {
  } else {
    const int ch_act = (h_active <= 0 || h_active > SG_H) ? SG_CH : (h_active + SG_C - 1) / SG_C;
    const int odd = n_start & 1;
    const int n0 = odd ? n_neurons / 2 : (n_neurons + 1) / 2;       // even addresses in the range
    const int a0 = (n_start + odd) >> 1, a1 = n_start >> 1;         // first lane address of each lane
    lanes_frame(x, y, n_start, n_neurons, a0, n0, a1, n_neurons - n0, ch_act);
    ++frames_run;
  }
  *status = frames_run;
}
