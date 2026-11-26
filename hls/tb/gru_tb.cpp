// Testbench for C simulation and C/RTL co-simulation (research guide, Step 5.5).
//
// Streams test_vectors.txt through the kernel frame by frame, as the board will,
// and requires every rate to match gru_ref_step bit for bit. Also checks the
// weight quantization against Python's weights_q.txt and reports accuracy
// against the float model (informational only). Returns nonzero on any mismatch.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../src/gru_kernel.h"
#include "gru_ref.h"

static bool read_matrix(const std::string &path, int &n, int &t, std::vector<float> &v) {
    std::ifstream f(path);
    if (!(f >> n >> t)) return false;
    v.resize((size_t)n * t);
    for (auto &x : v)
        if (!(f >> x)) return false;
    return true;
}

static double pearson(const std::vector<double> &a, const std::vector<double> &b) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); i++) ma += a[i], mb += b[i];
    ma /= a.size(), mb /= b.size();
    double sab = 0, saa = 0, sbb = 0;
    for (size_t i = 0; i < a.size(); i++) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    return (saa > 0 && sbb > 0) ? sab / std::sqrt(saa * sbb) : NAN;
}

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? std::string(argv[1]) + "/" : "";
    int N, T, N2, T2;
    std::vector<float> x, y_float;
    if (!read_matrix(dir + "test_vectors.txt", N, T, x) || !read_matrix(dir + "expected_float.txt", N2, T2, y_float) ||
        N != N2 || T != T2) {
        std::printf("FAIL: cannot read test_vectors.txt / expected_float.txt (run quant/export_hls.py)\n");
        return 1;
    }
    if (N > GRU_N_MAX) {
        std::printf("FAIL: %d test neurons > GRU_N_MAX %d\n", N, GRU_N_MAX);
        return 1;
    }

    // Quantize the float weights exactly as the kernel will see them.
    std::vector<ap_int<32> > words(GRU_N_WEIGHTS);
    for (int i = 0; i < GRU_N_WEIGHTS; i++) words[i] = to_word(weight_t(GRU_WEIGHTS_FLOAT[i]));
    int bad_weights = 0;
    std::ifstream wq(dir + "weights_q.txt");
    for (int i = 0; i < GRU_N_WEIGHTS; i++) {
        long long v;
        if (!(wq >> v) || v != words[i].to_int64()) bad_weights++;
    }
    if (bad_weights) std::printf("FAIL: %d weights differ from weights_q.txt\n", bad_weights);

    GruRefWeights ref_w;
    gru_ref_load(words.data(), ref_w);
    std::vector<state_t> ref_h((size_t)N * H, state_t(0));

    hls::stream<axis_word> in("in"), out("out");
    gru_kernel(in, out, words.data(), 0, GRU_CTRL_LOAD_WEIGHTS | GRU_CTRL_RESET_STATE);

    int mismatches = 0;
    std::vector<std::vector<double> > hw(N), fl(N);
    for (int t = 0; t < T; t++) {
        for (int n = 0; n < N; n++) {
            axis_word w;
            w.data = to_word(data_t(x[(size_t)t * N + n]));
            w.keep = -1;
            w.strb = -1;
            w.last = (n == N - 1);
            in.write(w);
        }
        gru_kernel(in, out, words.data(), N, 0);
        for (int n = 0; n < N; n++) {
            axis_word w = out.read();
            out_t got = from_word<out_t>(w.data);
            out_t want = gru_ref_step(ref_w, data_t(x[(size_t)t * N + n]), &ref_h[(size_t)n * H]);
            if (got != want || w.last != (n == N - 1)) {
                if (mismatches < 10)
                    std::printf("mismatch frame %d neuron %d: kernel %f ref %f\n", t, n, got.to_double(), want.to_double());
                mismatches++;
            }
            hw[n].push_back(got.to_double());
            fl[n].push_back(y_float[(size_t)t * N + n]);
        }
    }

    double max_err = 0, corr_sum = 0;
    int corr_n = 0;
    for (int n = 0; n < N; n++) {
        for (int t = 0; t < T; t++) max_err = std::fmax(max_err, std::fabs(hw[n][t] - fl[n][t]));
        double c = pearson(hw[n], fl[n]);
        if (!std::isnan(c)) corr_sum += c, corr_n++;
    }
    std::printf("%d neurons x %d frames, H=%d\n", N, T, H);
    std::printf("fixed vs float: max |err| %.5f, mean correlation %.5f\n", max_err, corr_n ? corr_sum / corr_n : NAN);
    std::printf("kernel vs reference: %d mismatches\n", mismatches);

    FILE *f = std::fopen((dir + "hw_outputs.txt").c_str(), "w");
    if (f) {
        std::fprintf(f, "%d %d\n", N, T);
        for (int t = 0; t < T; t++)
            for (int n = 0; n < N; n++) std::fprintf(f, "%.17g%c", hw[n][t], n == N - 1 ? '\n' : ' ');
        std::fclose(f);
    }

    bool pass = mismatches == 0 && bad_weights == 0;
    std::printf(pass ? "PASS\n" : "FAIL\n");
    return pass ? 0 : 1;
}
