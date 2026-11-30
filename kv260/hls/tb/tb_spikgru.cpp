// Bit-exact testbench: runs the kernel over the golden vectors from ref/export_golden.py and compares
// every output and the hidden state of the first 32 frames. Exit code 0 = all match.
// argv[1]: directory of the golden text files (default: golden_txt); argv[2]: tag prefix.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "spikgru_core.h"
#ifndef SG_NMAX
#define SG_NMAX 64
#endif

extern ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];
void spikgru_frame(const ap_int<16> *x, ap_uint<16> *y, const ap_uint<8> *ctrl, int n_neurons, bool reset_all);

// One row per line; accepts LF and CRLF (the golden files are written on Windows). Blank lines are skipped.
static std::vector<std::vector<long long>> load(const std::string &f) {
  std::vector<std::vector<long long>> m;
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);      // \r is whitespace for >>, so CRLF parses cleanly
    std::vector<long long> row;
    long long v;
    while (ss >> v) row.push_back(v);
    if (!ss.eof()) { fprintf(stderr, "%s: bad token in line %zu\n", f.c_str(), m.size() + 1); exit(2); }
    if (!row.empty()) m.push_back(row);
  }
  return m;
}

static void check_shape(const char *what, const std::vector<std::vector<long long>> &m, size_t rows, size_t cols) {
  bool ok = m.size() == rows;
  for (const auto &r : m) ok = ok && r.size() == cols;
  if (!ok) { fprintf(stderr, "%s: expected %zu rows x %zu columns\n", what, rows, cols); exit(2); }
}

int main(int argc, char **argv) {
  const std::string d = argc > 1 ? argv[1] : "golden_txt", t = argc > 2 ? argv[2] : "x";
  auto X = load(d + "/" + t + "_x.txt"), Y = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"), R = load(d + "/" + t + "_reset.txt"),
       H = load(d + "/" + t + "_h.txt");
  if (X.empty()) { fprintf(stderr, "no input frames\n"); return 2; }
  const int T = (int)X.size(), N = (int)X[0].size();
  if (N > SG_NMAX) { fprintf(stderr, "golden set has %d neurons, build holds SG_NMAX = %d\n", N, SG_NMAX); return 2; }
  check_shape("x", X, T, N); check_shape("y", Y, T, N); check_shape("bank", B, T, N); check_shape("reset", R, T, N);
  check_shape("h", H, H.size() < 32 ? H.size() : 32, (size_t)N * SG_H);
  long long mism_y = 0, mism_h = 0;
  for (int cfg = 0; cfg < 3; ++cfg) {
    // cfg 0: all N neurons per call; cfg 1: one neuron per call, N = 1; cfg 2: two neurons per call
    const int step = cfg == 0 ? N : (cfg == 1 ? 1 : 2);
    for (int n0 = 0; n0 + step <= (cfg == 0 ? N : N); n0 += step) {
      for (int i = 0; i < SG_NMAX; ++i) h_mem[i] = 0;
      for (int f = 0; f < T; ++f) {
        ap_int<16> x[SG_NMAX];
        ap_uint<16> y[SG_NMAX];
        ap_uint<8> ct[SG_NMAX];
        for (int i = 0; i < step; ++i) {
          x[i] = (ap_int<16>)X[f][n0 + i];
          ct[i] = (ap_uint<8>)(B[f][n0 + i] | (R[f][n0 + i] ? 0x80 : 0));
        }
        spikgru_frame(x, y, ct, step, false);
        for (int i = 0; i < step; ++i) {
          if ((long long)y[i] != Y[f][n0 + i]) {
            if (mism_y < 5) fprintf(stderr, "cfg %d neuron %d frame %d: y %lld expected %lld\n", cfg, n0 + i, f, (long long)y[i], Y[f][n0 + i]);
            ++mism_y;
          }
        }
        if (cfg == 0 && f < 32)
          for (int n = 0; n < N; ++n)
            for (int k = 0; k < SG_H; ++k) {
              const sg::h_t hv = (sg::h_t)h_mem[n].range((k + 1) * SG_HW - 1, k * SG_HW);
              if ((long long)hv != H[f][n * SG_H + k]) ++mism_h;
            }
      }
    }
  }
  printf("frames %d, neurons %d: output mismatches %lld, state mismatches (first 32 frames) %lld\n", T, N, mism_y, mism_h);
  printf("%s\n", (mism_y == 0 && mism_h == 0) ? "RESULT PASS" : "RESULT FAIL");
  return (mism_y || mism_h) ? 1 : 0;
}
