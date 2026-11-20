// GRU spike-inference kernel (research guide, Step 5).
//
// Baseline structure: neurons are processed one after another; within a
// neuron the gate-row loop is pipelined at II=1 with the H-wide recurrent dot
// products fully unrolled. Step 6 varies the unroll factor, the formats in
// gru_config.h and the clock, and interleaves neurons to hide the row-loop latency.

#include "gru_kernel.h"

#include "gru_math.h"

// On-chip weights, loaded once over AXI.
static weight_t w_ih[3][H], b_ih[3][H], b_hh[3][H];
static weight_t w_hh[3][H][H];
static weight_t w_out[H], b_out;

// Hidden state of every neuron; never leaves the kernel.
static state_t h_state[GRU_N_MAX][H];

static void load_weights(const ap_int<32> *weights) {
LOAD_GATES:
    for (int i = 0; i < 3 * H; i++) {
#pragma HLS PIPELINE II=1
        int g = i / H, j = i % H;
        w_ih[g][j] = from_word<weight_t>(weights[OFF_W_IH + i]);
        b_ih[g][j] = from_word<weight_t>(weights[OFF_B_IH + i]);
        b_hh[g][j] = from_word<weight_t>(weights[OFF_B_HH + i]);
    }
LOAD_HH:
    for (int i = 0; i < 3 * H * H; i++) {
#pragma HLS PIPELINE II=1
        int g = i / (H * H), j = (i / H) % H, k = i % H;
        w_hh[g][j][k] = from_word<weight_t>(weights[OFF_W_HH + i]);
    }
LOAD_OUT:
    for (int k = 0; k < H; k++) {
#pragma HLS PIPELINE II=1
        w_out[k] = from_word<weight_t>(weights[OFF_W_OUT + k]);
    }
    b_out = from_word<weight_t>(weights[OFF_B_OUT]);
}

static void reset_state() {
RESET:
    for (int n = 0; n < GRU_N_MAX; n++) {
#pragma HLS PIPELINE II=1
        for (int j = 0; j < H; j++) h_state[n][j] = 0;
    }
}

static out_t gru_step(data_t x, state_t h[H]) {
#pragma HLS INLINE off
    state_t h_new[H];
#pragma HLS ARRAY_PARTITION variable=h_new complete
ROW:
    for (int j = 0; j < H; j++) {
#pragma HLS PIPELINE II=1
        acc_t hh_r = b_hh[0][j], hh_z = b_hh[1][j], hh_n = b_hh[2][j];
    COL:
        for (int k = 0; k < H; k++) {
            hh_r += acc_t(w_hh[0][j][k] * h[k]);
            hh_z += acc_t(w_hh[1][j][k] * h[k]);
            hh_n += acc_t(w_hh[2][j][k] * h[k]);
        }
        h_new[j] = gru_row(x, h[j], w_ih[0][j], w_ih[1][j], w_ih[2][j],
                           b_ih[0][j], b_ih[1][j], b_ih[2][j], hh_r, hh_z, hh_n);
    }

    acc_t y = b_out;
OUT:
    for (int k = 0; k < H; k++) {
#pragma HLS UNROLL
        h[k] = h_new[k];
        y += acc_t(w_out[k] * h_new[k]);
    }
    return relu_out(y);
}

void gru_kernel(hls::stream<axis_word> &in, hls::stream<axis_word> &out,
                const ap_int<32> *weights, int n_neurons, int ctrl) {
#pragma HLS INTERFACE mode=axis port=in
#pragma HLS INTERFACE mode=axis port=out
#pragma HLS INTERFACE mode=m_axi port=weights offset=slave bundle=gmem depth=GRU_N_WEIGHTS
#pragma HLS INTERFACE mode=s_axilite port=weights
#pragma HLS INTERFACE mode=s_axilite port=n_neurons
#pragma HLS INTERFACE mode=s_axilite port=ctrl
#pragma HLS INTERFACE mode=s_axilite port=return

#pragma HLS ARRAY_PARTITION variable=w_ih dim=1 complete
#pragma HLS ARRAY_PARTITION variable=b_ih dim=1 complete
#pragma HLS ARRAY_PARTITION variable=b_hh dim=1 complete
#pragma HLS ARRAY_PARTITION variable=w_hh dim=1 complete
#pragma HLS ARRAY_PARTITION variable=w_hh dim=3 complete
#pragma HLS BIND_STORAGE variable=w_hh type=ram_1p impl=lutram
#pragma HLS ARRAY_PARTITION variable=w_out complete
#pragma HLS ARRAY_PARTITION variable=h_state dim=2 complete

    if (ctrl & GRU_CTRL_LOAD_WEIGHTS) load_weights(weights);
    if (ctrl & GRU_CTRL_RESET_STATE) reset_state();
    if (n_neurons > GRU_N_MAX) n_neurons = GRU_N_MAX;   // the host must never send more

NEURON:
    for (int n = 0; n < n_neurons; n++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=GRU_N_MAX
        data_t x = from_word<data_t>(in.read().data);

        state_t h[H];
#pragma HLS ARRAY_PARTITION variable=h complete
        for (int j = 0; j < H; j++) {
#pragma HLS UNROLL
            h[j] = h_state[n][j];
        }
        out_t y = gru_step(x, h);
        for (int j = 0; j < H; j++) {
#pragma HLS UNROLL
            h_state[n][j] = h[j];
        }

        axis_word w;
        w.data = to_word(y);
        w.keep = -1;
        w.strb = -1;
        w.last = (n == n_neurons - 1);
        out.write(w);
    }
}
