// Bit-exact software reference (research guide, Step 4.5): plain loops, no pragmas.
// Every kernel output must equal this, in C-sim, co-sim and on the board.
#pragma once

#include "gru_math.h"

struct GruRefWeights {
    weight_t w[GRU_N_WEIGHTS];
};

inline void gru_ref_load(const ap_int<32> *flat, GruRefWeights &wt) {
    for (int i = 0; i < GRU_N_WEIGHTS; i++) wt.w[i] = from_word<weight_t>(flat[i]);
}

// Advances one neuron's hidden state h by one frame and returns its spike rate.
inline out_t gru_ref_step(const GruRefWeights &wt, data_t x, state_t h[H]) {
    const weight_t *W_ih = wt.w + OFF_W_IH, *W_hh = wt.w + OFF_W_HH;
    const weight_t *b_ih = wt.w + OFF_B_IH, *b_hh = wt.w + OFF_B_HH;
    const weight_t *W_out = wt.w + OFF_W_OUT;

    state_t h_new[H];
    for (int j = 0; j < H; j++) {
        acc_t hh[3];
        for (int g = 0; g < 3; g++) {
            int row = g * H + j;
            hh[g] = b_hh[row];
            for (int k = 0; k < H; k++) hh[g] += acc_t(W_hh[row * H + k] * h[k]);
        }
        h_new[j] = gru_row(x, h[j], W_ih[j], W_ih[H + j], W_ih[2 * H + j],
                           b_ih[j], b_ih[H + j], b_ih[2 * H + j], hh[0], hh[1], hh[2]);
    }

    acc_t y = wt.w[OFF_B_OUT];
    for (int k = 0; k < H; k++) {
        h[k] = h_new[k];
        y += acc_t(W_out[k] * h[k]);
    }
    return relu_out(y);
}
