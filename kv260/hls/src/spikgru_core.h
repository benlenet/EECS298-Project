// SpikGRU kernel core: integer arithmetic that must match ref/fixed_gru.py bit for bit.
// Status: source only. It has NOT been synthesized (no license) and NOT been C-simulated on this
// machine (Smart App Control may block local executables; see env/TOOLCHAIN_REPORT.md).
// The C++ syntax is checked with g++ -fsyntax-only (see EXPERIMENTS.md, Phase 5).
#pragma once
#include <ap_int.h>
#include "generated/sg_config.h"   // SG_H, shifts, weights, LUTs (written by ref/export_golden.py)

namespace sg {

typedef ap_int<SG_XW> x_t;         // input dF/F
typedef ap_int<SG_WW> w_t;         // weights
typedef ap_int<SG_HW> h_t;         // hidden state and tanh output
typedef ap_uint<SG_GW> g_t;        // sigmoid output (holds exactly 1.0)
typedef ap_int<SG_PW> p_t;         // pre-activation (rounded)
typedef ap_int<SG_UW> u_t;         // W_hn h + b_hn
typedef ap_uint<SG_YW> y_t;        // output rate (relu, so unsigned)
typedef ap_int<SG_ACCW> acc_t;     // exact accumulators: proven bound in ref/fixed_gru.acc_report (integer bits <= 9 at 19 fraction bits)
typedef ap_int<SG_BW> b_t;         // biases, stored with the accumulator's fraction bits
typedef ap_int<64> wide_t;

// round half to even (AP_RND_CONV) and saturate (AP_SAT) after dropping SH fraction bits (SH >= 0)
template <int WO, int SH>
inline ap_int<WO> q_signed(const wide_t &v) {
#pragma HLS INLINE
  wide_t q;
  if (SH > 0) {
    wide_t f = v >> (SH > 0 ? SH : 1);                 // arithmetic shift: floor, also for negatives
    wide_t rem = v - (f << (SH > 0 ? SH : 1));
    const wide_t half = (wide_t)1 << (SH > 0 ? SH - 1 : 0);
    if (rem > half || (rem == half && (f & 1) == 1))
      f += 1;
    q = f;
  } else {
    q = v << (SH < 0 ? -SH : 0);
  }
  const wide_t hi = ((wide_t)1 << (WO - 1)) - 1, lo = -((wide_t)1 << (WO - 1));
  if (q > hi) q = hi;
  if (q < lo) q = lo;
  return (ap_int<WO>)q;
}

// unsigned output (relu result): the value is already >= 0, only the upper saturation applies
template <int WO, int SH>
inline ap_uint<WO> q_unsigned(const wide_t &v) {
#pragma HLS INLINE
  wide_t q;
  if (SH > 0) {
    wide_t f = v >> (SH > 0 ? SH : 1);
    wide_t rem = v - (f << (SH > 0 ? SH : 1));
    const wide_t half = (wide_t)1 << (SH > 0 ? SH - 1 : 0);
    if (rem > half || (rem == half && (f & 1) == 1))
      f += 1;
    q = f;
  } else {
    q = v << (SH < 0 ? -SH : 0);
  }
  const wide_t hi = ((wide_t)1 << WO) - 1;
  if (q > hi) q = hi;
  if (q < 0) q = 0;
  return (ap_uint<WO>)q;
}

// nearest-node half tables (see ref/gen_luts.py): idx = min((|a| + 2^(s-1)) >> s, n-1), s = p.f - step_bits
inline ap_uint<SG_GW> sg_sigmoid(const p_t a) {
#pragma HLS INLINE
  ap_int<SG_PW + 2> ax = (a < 0) ? ap_int<SG_PW + 2>(-a) : ap_int<SG_PW + 2>(a);
  const int s = SG_P_F - SG_SIG_STEP;
  ap_int<SG_PW + 2> idx = (ax + ((ap_int<SG_PW + 2>)1 << (s - 1))) >> s;
  if (idx > SG_NHALF - 1) idx = SG_NHALF - 1;
  const ap_uint<SG_GW> v = SG_LUT_SIGMOID[(int)idx];
  return (a < 0) ? (ap_uint<SG_GW>)(((ap_uint<SG_GW + 1>)1 << SG_GF) - v) : v;
}

inline h_t sg_tanh(const p_t a) {
#pragma HLS INLINE
  ap_int<SG_PW + 2> ax = (a < 0) ? ap_int<SG_PW + 2>(-a) : ap_int<SG_PW + 2>(a);
  const int s = SG_P_F - SG_TANH_STEP;
  ap_int<SG_PW + 2> idx = (ax + ((ap_int<SG_PW + 2>)1 << (s - 1))) >> s;
  if (idx > SG_NHALF - 1) idx = SG_NHALF - 1;
  const h_t v = SG_LUT_TANH[(int)idx];
  return (a < 0) ? (h_t)(-v) : v;
}

// One neuron, one frame, from the accumulated recurrent sums. acc_hh[g] = sum_j Wh[g][j] * h[j] (exact).
// wi, b, bhn, wo, bo: the neuron's bank (row of the per-bank arrays). Returns h' in h_new[] and the rate in y.
// Matches FixedGRU.step.
inline void sg_update(const w_t wi[3 * SG_H * SG_D], const b_t b[3 * SG_H], const b_t bhn[SG_H], const w_t wo[SG_H], const b_t bo,
                      const acc_t acc_hh[3 * SG_H], const x_t x, const h_t h_old[SG_H], h_t h_new[SG_H], y_t &y) {
#pragma HLS INLINE
  acc_t xh[3 * SG_H];
#pragma HLS ARRAY_PARTITION variable=xh complete
  for (int g = 0; g < 3 * SG_H; ++g) {
#pragma HLS UNROLL
    wide_t v = 0;
    for (int d = 0; d < SG_D; ++d)
      v += (wide_t)wi[g * SG_D + d] * (wide_t)x;          // SG_D == 1 in this build
    xh[g] = v << SG_SH_XH;
  }
  g_t r[SG_H], z[SG_H];
#pragma HLS ARRAY_PARTITION variable=r complete
#pragma HLS ARRAY_PARTITION variable=z complete
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    const wide_t ar = (wide_t)xh[i] + ((wide_t)acc_hh[i] << SG_SH_HH) + b[i];
    const wide_t az = (wide_t)xh[SG_H + i] + ((wide_t)acc_hh[SG_H + i] << SG_SH_HH) + b[SG_H + i];
    r[i] = sg_sigmoid(q_signed<SG_PW, SG_SH_P>(ar));
    z[i] = sg_sigmoid(q_signed<SG_PW, SG_SH_P>(az));
  }
  wide_t o = (wide_t)bo;
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    const u_t u = q_signed<SG_UW, SG_SH_U>(((wide_t)acc_hh[2 * SG_H + i] << SG_SH_HH) + bhn[i]);
    const wide_t an = (((wide_t)xh[2 * SG_H + i] + b[2 * SG_H + i]) << SG_SH_NX) + (((wide_t)r[i] * (wide_t)u) << SG_SH_RU);
    const h_t n = sg_tanh(q_signed<SG_PW, SG_SH_N>(an));
    const wide_t mix = ((wide_t)n << SG_GF) + (wide_t)z[i] * ((wide_t)h_old[i] - (wide_t)n);
    h_new[i] = q_signed<SG_HW, SG_SH_H>(mix);
  }
  for (int i = 0; i < SG_H; ++i) {
#pragma HLS UNROLL
    o += (wide_t)wo[i] * (wide_t)h_new[i];
  }
  const p_t op = q_signed<SG_PW, SG_SH_O>(o);
  const wide_t t = (op > 0) ? (wide_t)((wide_t)op << SG_SH_OP) : (wide_t)0;       // relu
  y = q_unsigned<SG_YW, SG_SH_Y>(t);
}

} // namespace sg
