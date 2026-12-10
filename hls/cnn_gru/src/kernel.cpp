#include "kernel.h"
#include "model_data.h"

using std::int16_t;
using std::int32_t;
using std::int64_t;

constexpr int ACC_F = WEIGHT_F + STATE_F;
constexpr int ONE = 1 << STATE_F;
constexpr int LUT_BOUND = LUT_LIMIT << LUT_STEP_F;

static int64_t rounded_shift(int64_t value, int bits) {
#pragma HLS INLINE
    const int64_t magnitude = value < 0 ? -value : value;
    const int64_t rounded = (magnitude + (int64_t{1} << (bits - 1))) >> bits;
    return value < 0 ? -rounded : rounded;
}

static int16_t lookup(const int16_t *table, int64_t value) {
#pragma HLS INLINE
    int64_t index = rounded_shift(value, ACC_F - LUT_STEP_F);
    if (index < -LUT_BOUND) index = -LUT_BOUND;
    if (index > LUT_BOUND) index = LUT_BOUND;
    return table[index + LUT_BOUND];
}

#ifdef MODEL_CNN_GRU
static void convolve(int16_t input, int16_t history[CNN_TAPS - 1], int16_t features[CNN_CHANNELS]) {
    int16_t window[CNN_TAPS];
#pragma HLS ARRAY_PARTITION variable=window complete
    for (int tap = 0; tap < CNN_TAPS - 1; ++tap) {
        window[tap] = history[tap];
    }
    window[CNN_TAPS - 1] = input;
    for (int tap = 0; tap < CNN_TAPS - 1; ++tap) {
        history[tap] = window[tap + 1];
    }
    for (int c = 0; c < CNN_CHANNELS; ++c) {
        int64_t sum = int64_t{B_CONV[c]} * (1 << INPUT_F);
        for (int tap = 0; tap < CNN_TAPS; ++tap) {
#pragma HLS PIPELINE II=1
            sum += int32_t{W_CONV[c][tap]} * window[tap];
        }
        const int64_t feature = rounded_shift(sum, INPUT_F + WEIGHT_F - FEATURE_F);
        features[c] = feature < 0 ? 0 : feature > 32767 ? 32767 : static_cast<int16_t>(feature);
    }
}

static int16_t step(const int16_t features[CNN_CHANNELS], int16_t state[HIDDEN]) {
#else
static int16_t step(int16_t input, int16_t state[HIDDEN]) {
#endif
    int16_t next[HIDDEN];
    for (int j = 0; j < HIDDEN; ++j) {
        int64_t a[GATES], b[GATES];
#pragma HLS ARRAY_PARTITION variable=a complete
#pragma HLS ARRAY_PARTITION variable=b complete
        for (int g = 0; g < GATES; ++g) {
            const int row = g * HIDDEN + j;
#ifdef MODEL_CNN_GRU
            int64_t input_sum = 0;
            for (int c = 0; c < CNN_CHANNELS; ++c) {
#pragma HLS PIPELINE II=1
                input_sum += int32_t{W_INPUT[row][c]} * features[c];
            }
            a[g] = input_sum * (1 << (STATE_F - FEATURE_F)) + int64_t{B_INPUT[row]} * ONE;
#else
            const int32_t product = int32_t{W_INPUT[row]} * input;
            a[g] = int64_t{product} * (1 << (STATE_F - INPUT_F))
                 + int64_t{B_INPUT[row]} * ONE;
#endif
#if MODEL_LIGRU
            b[g] = 0;
#else
            b[g] = int64_t{B_RECURRENT[row]} * ONE;
#endif
            for (int k = 0; k < HIDDEN; ++k) {
#pragma HLS PIPELINE II=1
                b[g] += int32_t{W_RECURRENT[row][k]} * state[k];
            }
        }
#if MODEL_LIGRU
        const int32_t update = lookup(SIGMOID_TABLE, a[0] + b[0]);
        int64_t candidate_acc = a[1] + b[1];
        if (candidate_acc < 0) candidate_acc = 0;
        if (candidate_acc > (int64_t{1} << ACC_F)) candidate_acc = int64_t{1} << ACC_F;
        const int32_t candidate = static_cast<int32_t>(rounded_shift(candidate_acc, ACC_F - STATE_F));
#else
        const int16_t reset_gate = lookup(SIGMOID_TABLE, a[0] + b[0]);
        const int32_t update = lookup(SIGMOID_TABLE, a[1] + b[1]);
        const int32_t candidate = lookup(TANH_TABLE, a[2] + rounded_shift(reset_gate * b[2], STATE_F));
#endif
        next[j] = static_cast<int16_t>(rounded_shift(update * state[j] + (ONE - update) * candidate, STATE_F));
    }

    int64_t readout = int64_t{B_READOUT} * ONE;
    for (int j = 0; j < HIDDEN; ++j) {
#pragma HLS PIPELINE II=1
        state[j] = next[j];
        readout += int32_t{W_READOUT[j]} * next[j];
    }
    const int64_t rate = rounded_shift(readout, ACC_F - OUTPUT_F);
    if (rate < 0) return 0;
    if (rate > 32767) return 32767;
    return static_cast<int16_t>(rate);
}

extern "C" void recurrent_frame(const int16_t samples[MAX_NEURONS], int16_t rates[MAX_NEURONS],
                                unsigned neurons, bool reset) {
#pragma HLS INTERFACE m_axi port=samples offset=slave bundle=input_mem depth=1024
#pragma HLS INTERFACE m_axi port=rates offset=slave bundle=output_mem depth=1024
#pragma HLS INTERFACE s_axilite port=samples bundle=control
#pragma HLS INTERFACE s_axilite port=rates bundle=control
#pragma HLS INTERFACE s_axilite port=neurons bundle=control
#pragma HLS INTERFACE s_axilite port=reset bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    static int16_t states[MAX_NEURONS][HIDDEN];
#ifdef MODEL_CNN_GRU
    static int16_t histories[MAX_NEURONS][CNN_TAPS - 1];
#endif
    if (neurons > MAX_NEURONS) return;
    if (reset) {
        for (int n = 0; n < MAX_NEURONS; ++n) {
            for (int j = 0; j < HIDDEN; ++j) {
#pragma HLS PIPELINE II=1
                states[n][j] = 0;
            }
#ifdef MODEL_CNN_GRU
            for (int tap = 0; tap < CNN_TAPS - 1; ++tap) {
#pragma HLS PIPELINE II=1
                histories[n][tap] = 0;
            }
#endif
        }
    }
    for (unsigned n = 0; n < neurons; ++n) {
#ifdef MODEL_CNN_GRU
        int16_t features[CNN_CHANNELS];
        convolve(samples[n], histories[n], features);
        rates[n] = step(features, states[n]);
#else
        rates[n] = step(samples[n], states[n]);
#endif
    }
}
