// Runs the bit-exact reference (hls/include/gru_ref.h) over whole recordings for quant/accuracy.py.
//
//   ref_runner <dir>
//
// Reads <dir>/weights_q.txt (raw weight words, from quant/export_hls.py) and <dir>/traces.bin:
// int32 recording count, then per recording int32 T and T int32 raw data_t words. Each
// recording starts from a zero hidden state (and, with the conv front end, zero past samples). Writes <dir>/rates.bin: T int32 raw out_t words
// per recording, in the same order. Compiled against the generated headers in <dir>, so
// the formats are exactly those the kernel is built with.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "gru_ref.h"

static GruRefWeights wt;

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: ref_runner <dir>\n");
        return 2;
    }
    std::string dir = std::string(argv[1]) + "/";

    std::vector<ap_int<32> > words(GRU_N_WEIGHTS);
    std::ifstream wq(dir + "weights_q.txt");
    for (int i = 0; i < GRU_N_WEIGHTS; i++) {
        long long v;
        if (!(wq >> v)) {
            std::fprintf(stderr, "cannot read weight %d from weights_q.txt\n", i);
            return 1;
        }
        words[i] = v;
    }
    gru_ref_load(words.data(), wt);

    FILE *in = std::fopen((dir + "traces.bin").c_str(), "rb");
    FILE *out = std::fopen((dir + "rates.bin").c_str(), "wb");
    if (!in || !out) {
        std::fprintf(stderr, "cannot open traces.bin / rates.bin in %s\n", dir.c_str());
        return 1;
    }
    int32_t n_recs;
    if (std::fread(&n_recs, 4, 1, in) != 1) return 1;
    std::vector<int32_t> x, y;
    for (int r = 0; r < n_recs; r++) {
        int32_t T;
        if (std::fread(&T, 4, 1, in) != 1) return 1;
        x.resize(T);
        y.resize(T);
        if (std::fread(x.data(), 4, T, in) != (size_t)T) return 1;
        state_t h[H];
        for (int k = 0; k < H; k++) h[k] = 0;
#if GRU_CONV_TAPS > 0
        data_t xh[CONV_K - 1];
        for (int k = 0; k < CONV_K - 1; k++) xh[k] = 0;
        for (int t = 0; t < T; t++)
            y[t] = to_word(gru_ref_step_conv(wt, from_word<data_t>(ap_int<32>(x[t])), xh, h)).to_int();
#else
        for (int t = 0; t < T; t++)
            y[t] = to_word(gru_ref_step(wt, from_word<data_t>(ap_int<32>(x[t])), h)).to_int();
#endif
        std::fwrite(y.data(), 4, T, out);
    }
    std::fclose(in);
    std::fclose(out);
    return 0;
}
