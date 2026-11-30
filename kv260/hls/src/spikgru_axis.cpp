// SpikGRU kernel, AXI4-Stream variant (for an AXI DMA): per RUN_FRAME the kernel reads n_neurons samples from `in`
// (bits 15:0 of each 32-bit beat = raw x, neuron order) and writes n_neurons rates to `out` (bits 15:0, TLAST on the
// last neuron). Weights, bank map and resets come through m_axi and s_axilite exactly as in spikgru_top.cpp; the
// core (state, commands, frame loop) is shared through spikgru_kernel.h. Other commands touch no stream.
#include <ap_axi_sdata.h>
#include <hls_stream.h>
#include "spikgru_core.h"

typedef ap_axiu<32, 0, 0, 0> sg_axis_t;

static inline sg::x_t sg_read(hls::stream<sg_axis_t> &s, int) {
#pragma HLS INLINE
  const sg_axis_t a = s.read();
  return (sg::x_t)(ap_int<16>)(ap_uint<16>)a.data.range(15, 0);
}

static inline void sg_write(hls::stream<sg_axis_t> &s, int, sg::y_t v, bool last) {
#pragma HLS INLINE
  sg_axis_t o;
  o.data = 0;
  o.data.range(15, 0) = (ap_uint<16>)v;
  o.keep = -1;
  o.strb = -1;
  o.last = last;
  s.write(o);
}

#include "spikgru_kernel.h"

void spikgru_axis(hls::stream<sg_axis_t> &in, hls::stream<sg_axis_t> &out, const ap_int<64> *payload,
                  const ap_uint<8> *nmap, int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE m_axi port=payload offset=slave bundle=gmem2 depth=4096
#pragma HLS INTERFACE m_axi port=nmap offset=slave bundle=gmem2 depth=64
#pragma HLS INTERFACE s_axilite port=cmd
#pragma HLS INTERFACE s_axilite port=arg
#pragma HLS INTERFACE s_axilite port=n_neurons
#pragma HLS INTERFACE s_axilite port=h_active
#pragma HLS INTERFACE s_axilite port=status
#pragma HLS INTERFACE s_axilite port=return
  sg_dispatch(in, out, payload, nmap, cmd, arg, n_neurons, h_active, status);
}
