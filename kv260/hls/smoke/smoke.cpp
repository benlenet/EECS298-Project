#include "smoke.h"

void smoke_top(const data_t a[N], const data_t b[N], data_t *out) {
#pragma HLS INTERFACE m_axi port=a bundle=gmem depth=64
#pragma HLS INTERFACE m_axi port=b bundle=gmem depth=64
#pragma HLS INTERFACE s_axilite port=a
#pragma HLS INTERFACE s_axilite port=b
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=return
  acc_t acc = 0;
LOOP:
  for (int i = 0; i < N; ++i) {
#pragma HLS PIPELINE II=2
    acc += a[i] * b[i];
  }
  *out = acc;
}
