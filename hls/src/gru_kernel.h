#pragma once

#include <ap_axi_sdata.h>
#include <hls_stream.h>

#include "gru_types.h"

// One 32-bit word per neuron: a data_t sample in, an out_t rate out (raw bits, sign-extended).
typedef ap_axis<32, 0, 0, 0> axis_word;

// Bits of `ctrl`, applied before the frame is processed.
const int GRU_CTRL_LOAD_WEIGHTS = 0x1;   // copy GRU_N_WEIGHTS words from `weights` into on-chip memory
const int GRU_CTRL_RESET_STATE  = 0x2;   // zero the hidden state of every neuron

// Processes one frame: reads n_neurons samples from `in`, updates each neuron's
// hidden state on chip and writes n_neurons rates to `out` (TLAST on the last).
// Call with n_neurons = 0 to only load weights or reset state.
void gru_kernel(hls::stream<axis_word> &in, hls::stream<axis_word> &out,
                const ap_int<32> *weights, int n_neurons, int ctrl);
