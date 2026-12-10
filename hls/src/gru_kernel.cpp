// GRU spike-inference kernel (research guide, Steps 5-6).
//
// Neurons are interleaved: one pipeline at II=1 walks every (neuron, gate row)
// pair, so row 0 of neuron n+1 enters the cycle after row H-1 of neuron n and a
// frame takes about n_neurons * H cycles plus one pipeline fill. Each row's
// H-wide recurrent dot products are fully unrolled. Neurons are independent
// within a frame, which is what makes the interleaving legal (see STEP).

#include "gru_kernel.h"

#include "gru_math.h"

static_assert(GRU_CONV_TAPS == 0, "the kernel has no conv front end yet; only hls/include/gru_ref.h does");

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

    // Neuron n's old state, read once on its row 0 and held for its H rows,
    // while each row's new value is written straight back to h_state[n][j].
    state_t h_old[H];
#pragma HLS ARRAY_PARTITION variable=h_old complete
    data_t x = 0;
    acc_t y = 0;
    int n = 0, j = 0;

    // Iteration (n, j) writes only h_state[n][j], and every later iteration in
    // flight reads only later neurons' rows (n' > n, all distinct since
    // n_neurons <= GRU_N_MAX), so there is no true dependence through h_state.
STEP:
    for (int i = 0; i < n_neurons * H; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=H max=GRU_N_MAX*H
#pragma HLS DEPENDENCE variable=h_state type=inter false
        if (j == 0) {
            x = from_word<data_t>(in.read().data);
            for (int k = 0; k < H; k++) {
#pragma HLS UNROLL
                h_old[k] = h_state[n][k];
            }
        }

        acc_t hh_r = b_hh[0][j], hh_z = b_hh[1][j], hh_n = b_hh[2][j];
    COL:
        for (int k = 0; k < H; k++) {
#pragma HLS UNROLL
            hh_r += acc_t(w_hh[0][j][k] * h_old[k]);
            hh_z += acc_t(w_hh[1][j][k] * h_old[k]);
            hh_n += acc_t(w_hh[2][j][k] * h_old[k]);
        }
        state_t h_new = gru_row(x, h_old[j], w_ih[0][j], w_ih[1][j], w_ih[2][j],
                                b_ih[0][j], b_ih[1][j], b_ih[2][j], hh_r, hh_z, hh_n);
        h_state[n][j] = h_new;

        // Output layer, one term per row in the reference's order k = 0..H-1.
        y = (j == 0 ? acc_t(b_out) : y) + acc_t(w_out[j] * h_new);
        if (j == H - 1) {
            axis_word w;
            w.data = to_word(relu_out(y));
            w.keep = -1;
            w.strb = -1;
            w.last = (n == n_neurons - 1);
            out.write(w);
        }

        if (j == H - 1) {
            j = 0;
            n++;
        } else {
            j++;
        }
    }
}
