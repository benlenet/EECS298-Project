// Scalar GRU arithmetic shared by the kernel and the reference, so both round identically.
#pragma once

#include "gru_tables.h"   // generated: weights and activation LUTs
#include "gru_types.h"

inline int act_lut_index(acc_t x) {
#pragma HLS INLINE
    if (x < acc_t(-ACT_LUT_RANGE)) return 0;
    if (x >= acc_t(ACT_LUT_RANGE)) return ACT_LUT_SIZE - 1;
    ap_fixed<GRU_ACC_W + 1, GRU_ACC_I + 1> shifted = x + acc_t(ACT_LUT_RANGE);   // [0, 2 * range)
    return (shifted * ACT_LUT_SCALE).to_int();                                    // floor; scale is a power of two
}

inline act_t sigmoid_lut(acc_t x) {
#pragma HLS INLINE
    return SIGMOID_LUT[act_lut_index(x)];
}

inline act_t tanh_lut(acc_t x) {
#pragma HLS INLINE
    return TANH_LUT[act_lut_index(x)];
}

// One gate row: r, z, n from the row's input term and recurrent dot products,
// then h' = (1 - z) * n + z * h, exactly as torch.nn.GRU orders it.
inline state_t gru_row(data_t x, state_t h_j,
                       weight_t wi_r, weight_t wi_z, weight_t wi_n,
                       weight_t bi_r, weight_t bi_z, weight_t bi_n,
                       acc_t hh_r, acc_t hh_z, acc_t hh_n) {
#pragma HLS INLINE
    act_t r = sigmoid_lut(acc_t(wi_r * x) + bi_r + hh_r);
    act_t z = sigmoid_lut(acc_t(wi_z * x) + bi_z + hh_z);
    act_t n = tanh_lut(acc_t(wi_n * x) + bi_n + acc_t(r * hh_n));
    return state_t((1 - z) * n + z * h_j);
}

// The same row when the input terms (bias included) are already summed, as with the conv
// front end's C inputs: xi_g = b_ih[g] + sum_c W_ih[g][c] * u[c].
inline state_t gru_row_pre(acc_t xi_r, acc_t xi_z, acc_t xi_n, state_t h_j,
                           acc_t hh_r, acc_t hh_z, acc_t hh_n) {
#pragma HLS INLINE
    act_t r = sigmoid_lut(xi_r + hh_r);
    act_t z = sigmoid_lut(xi_z + hh_z);
    act_t n = tanh_lut(xi_n + acc_t(r * hh_n));
    return state_t((1 - z) * n + z * h_j);
}

inline out_t relu_out(acc_t y) {
#pragma HLS INLINE
    return y < 0 ? out_t(0) : out_t(y);
}
