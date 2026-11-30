// Bit-exact testbench for spikgru_top (command interface) against the golden vectors of ref/export_golden.py.
// The host protocol reproduces the golden stream: per frame RESET_STATE for neurons flagged in _reset.txt,
// SET_BANKMAP when a neuron's bank changes, then RUN_FRAME. Banks come from _payload.txt via LOAD_BANK.
//
// Configurations (all must match every output; cfg 0 also every state word of the first 32 frames):
//   cfg 0  all N neurons per call, with a shadow-bank (L1 prefetch) scenario: only banks 0 and 1 are loaded at
//          the start; at frame 100 bank 3 is loaded with bank 0's payload (a decoy), at frame 200 bank 2 and at
//          frame 250 bank 3 get their real payloads. No neuron uses banks 2 or 3 before frame 300, so the stream
//          must be unaffected, and from frame 300 the prefetched banks must be the real ones.
//   cfg 1  one neuron per call (N = 1: each neuron comes back in the very next call; tests the h_mem dependence)
//   cfg 2  two neurons per call
// argv[1]: directory of the golden text files (default golden); argv[2]: tag; argv[3]: h_active list (e.g. 16,32;
// 0 = SG_H); argv[4]: number of frames to use (0 = all).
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
#ifndef SG_C
#define SG_C 4                    // must match the kernel build (only printed here)
#endif
#define SG_PAYLOAD_TB (3 * SG_H * SG_D + 3 * SG_H * SG_H + 3 * SG_H + SG_H + SG_H + 1)

#ifndef SG_COSIM                                  // co-sim build: the kernel state is internal, no state check
extern ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];
#endif
enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3 };

#ifdef SG_AXIS
// AXI4-Stream variant (spikgru_axis.cpp): this adapter gives it the same call shape as spikgru_top. It also checks
// the stream protocol: RUN_FRAME consumes exactly n samples and emits exactly n beats with TLAST only on the last;
// every other command leaves both streams untouched.
#include <ap_axi_sdata.h>
#include <hls_stream.h>
typedef ap_axiu<32, 0, 0, 0> sg_axis_t;
void spikgru_axis(hls::stream<sg_axis_t> &in, hls::stream<sg_axis_t> &out, const ap_int<64> *payload,
                  const ap_uint<8> *nmap, int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status);
static long long axis_errors = 0;
static void spikgru_call(const ap_int<16> *x, ap_uint<16> *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
                         int cmd, int arg, int n, int h_active, ap_uint<32> *status) {
  hls::stream<sg_axis_t> in("in"), out("out");
  if (cmd == RUN_FRAME)
    for (int i = 0; i < n; ++i) {
      sg_axis_t a;
      a.data = 0;
      a.data.range(15, 0) = (ap_uint<16>)x[i].range(15, 0);
      a.keep = -1;
      a.strb = -1;
      a.last = i == n - 1;
      in.write(a);
    }
  spikgru_axis(in, out, payload, nmap, cmd, arg, n, h_active, status);
  if (!in.empty()) {                                   // samples left over: the kernel read too few
    ++axis_errors;
    while (!in.empty()) in.read();
  }
  int got = 0;
  while (!out.empty()) {
    const sg_axis_t o = out.read();
    if (cmd == RUN_FRAME && got < n) {
      y[got] = (ap_uint<16>)o.data.range(15, 0);
      if ((bool)o.last != (got == n - 1)) ++axis_errors;
    }
    ++got;
  }
  if (got != (cmd == RUN_FRAME ? n : 0)) ++axis_errors;
}
#else
// Memory-mapped variant (spikgru_top.cpp): x and y are arrays of 128-bit words, 8 neurons per word (neuron 8w + l in
// bits 16l+15 : 16l). This adapter packs and unpacks them and checks the interface: RUN_FRAME must write exactly
// ceil(n/8) words of y with zeros in the lanes past neuron n-1, and no other command may write y (guard words).
typedef ap_uint<128> sg_word_t;
void spikgru_top(const sg_word_t *x, sg_word_t *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status);
static long long axis_errors = 0;                     // interface errors (name shared with the stream variant)
static sg_word_t xw[(SG_NMAX + 7) / 8 + 2], yw[(SG_NMAX + 7) / 8 + 2];
static void spikgru_call(const ap_int<16> *x, ap_uint<16> *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
                         int cmd, int arg, int n, int h_active, ap_uint<32> *status) {
  const int nw = (n + 7) / 8;
  sg_word_t guard = 0;
  for (int l = 0; l < 8; ++l) guard.range(16 * l + 15, 16 * l) = 0xA5C3 ^ l;
  for (int w = 0; w <= nw; ++w) { xw[w] = 0; yw[w] = guard; }
  if (cmd == RUN_FRAME)
    for (int i = 0; i < n; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)x[i].range(15, 0);
  spikgru_top(xw, yw, payload, nmap, cmd, arg, n, h_active, status);
  if (cmd == RUN_FRAME) {
    for (int i = 0; i < n; ++i) y[i] = (ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
    for (int i = n; i < nw * 8; ++i) axis_errors += yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) != 0;
    axis_errors += yw[nw] != guard;
  } else {
    for (int w = 0; w <= nw; ++w) axis_errors += yw[w] != guard;
  }
}
#endif

typedef std::vector<std::vector<long long>> mat;

static mat load(const std::string &f) {
  mat m;
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::vector<long long> row;
    long long v;
    while (ss >> v) row.push_back(v);
    if (!ss.eof()) { fprintf(stderr, "%s: bad token in line %zu\n", f.c_str(), m.size() + 1); exit(2); }
    if (!row.empty()) m.push_back(row);
  }
  return m;
}

static void check_shape(const char *what, const mat &m, size_t rows, size_t cols) {
  bool ok = m.size() == rows;
  for (const auto &r : m) ok = ok && r.size() == cols;
  if (!ok) { fprintf(stderr, "%s: expected %zu rows x %zu columns\n", what, rows, cols); exit(2); }
}

static ap_uint<32> st;
static ap_int<16> xb[SG_NMAX];
static ap_uint<16> yb[SG_NMAX];
static ap_uint<8> mb[SG_NMAX];
static ap_int<64> pb[SG_PAYLOAD_TB];

static int H_ACT = SG_H;          // h_active register (K2); argv[3] may list several values, e.g. "16,32"

static void load_bank(const mat &P, int src, int dst) {
  for (int i = 0; i < SG_PAYLOAD_TB; ++i) pb[i] = (ap_int<64>)P[src][i];
  spikgru_call(xb, yb, pb, mb, LOAD_BANK, dst, 0, H_ACT, &st);
}

int main(int argc, char **argv) {
  const std::string d = argc > 1 ? argv[1] : "golden", t = argc > 2 ? argv[2] : "x";
  mat X = load(d + "/" + t + "_x.txt"), Y = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
      R = load(d + "/" + t + "_reset.txt"), H = load(d + "/" + t + "_h.txt"), P = load(d + "/" + t + "_payload.txt");
  if (X.empty()) { fprintf(stderr, "no input frames\n"); return 2; }
  const int tmax = argc > 4 ? atoi(argv[4]) : 0;              // argv[4]: use only the first tmax frames (co-sim)
  if (tmax > 0 && tmax < (int)X.size())
    for (mat *m : {&X, &Y, &B, &R}) m->resize(tmax);
  if ((int)H.size() > (int)X.size()) H.resize(X.size());
  const int T = (int)X.size(), N = (int)X[0].size();
  if (N > SG_NMAX) { fprintf(stderr, "golden set has %d neurons, build holds SG_NMAX = %d\n", N, SG_NMAX); return 2; }
  check_shape("x", X, T, N); check_shape("y", Y, T, N); check_shape("bank", B, T, N); check_shape("reset", R, T, N);
  check_shape("h", H, H.size() < 32 ? H.size() : 32, (size_t)N * SG_H);
  check_shape("payload", P, SG_NBANK, SG_PAYLOAD_TB);
  // the shadow scenario needs: banks 2 and 3 unused before frame 300, and bank 3 differing from bank 0
  for (int f = 0; f < 300 && f < T; ++f)
    for (int n = 0; n < N; ++n)
      if (B[f][n] >= 2) { fprintf(stderr, "golden schedule uses bank %lld before frame 300\n", B[f][n]); return 2; }
  int differ = 0;
  for (int i = 0; i < SG_PAYLOAD_TB; ++i) differ += P[0][i] != P[3][i];
  if (SG_NBANK < 4 || differ == 0) { fprintf(stderr, "decoy bank would equal the real one; shadow test vacuous\n"); return 2; }

  std::vector<int> h_list;
  if (argc > 3) {
    std::stringstream ss(argv[3]);
    std::string tok;
    while (std::getline(ss, tok, ',')) h_list.push_back(atoi(tok.c_str()));
  }
  if (h_list.empty()) h_list.push_back(SG_H);
  long long calls = 0;
  bool pass = true;
  for (const int ha : h_list) {
  H_ACT = ha;
  long long mism_y = 0, mism_h = 0;
  for (int cfg = 0; cfg < 3; ++cfg) {
    const int step = cfg == 0 ? N : (cfg == 1 ? 1 : 2);
    for (int n0 = 0; n0 + step <= N; n0 += step) {
      // start every group from a zero state through the RESET_STATE command (not by writing the C model's h_mem,
      // which an RTL co-simulation would not see)
      for (int i = 0; i < step; ++i) mb[i] = 0x80;
      spikgru_call(xb, yb, pb, mb, RESET_STATE, 0, step, H_ACT, &st);
      if (cfg == 0) { load_bank(P, 0, 0); load_bank(P, 1, 1); }
      else for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
      for (int i = 0; i < step; ++i) mb[i] = (ap_uint<8>)B[0][n0 + i];
      spikgru_call(xb, yb, pb, mb, SET_BANKMAP, 0, step, H_ACT, &st);
      for (int f = 0; f < T; ++f) {
        if (cfg == 0 && f == 100) load_bank(P, 0, 3);            // decoy into the shadow bank
        if (cfg == 0 && f == 200) load_bank(P, 2, 2);            // prefetch
        if (cfg == 0 && f == 250) load_bank(P, 3, 3);            // prefetch overwrites the decoy
        bool any_reset = false, any_switch = false;
        for (int i = 0; i < step; ++i) {
          any_reset |= R[f][n0 + i] != 0;
          any_switch |= f > 0 && B[f][n0 + i] != B[f - 1][n0 + i];
        }
        if (any_reset) {
          for (int i = 0; i < step; ++i) mb[i] = R[f][n0 + i] ? 0x80 : 0;
          spikgru_call(xb, yb, pb, mb, RESET_STATE, 0, step, H_ACT, &st);
        }
        if (any_switch) {
          for (int i = 0; i < step; ++i) mb[i] = (ap_uint<8>)B[f][n0 + i];
          spikgru_call(xb, yb, pb, mb, SET_BANKMAP, 0, step, H_ACT, &st);
        }
        for (int i = 0; i < step; ++i) xb[i] = (ap_int<16>)X[f][n0 + i];
        const int gb = (int)B[f][n0];          // global bank for K4 (ignored by the per-neuron build)
#ifdef SG_GLOBAL_BANK
        for (int i = 1; i < step; ++i)
          if (B[f][n0 + i] != gb) { fprintf(stderr, "K4 build needs one bank per call (frame %d)\n", f); return 2; }
#endif
        spikgru_call(xb, yb, pb, mb, RUN_FRAME, gb, step, H_ACT, &st);
        ++calls;
        for (int i = 0; i < step; ++i) {
          if ((long long)yb[i] != Y[f][n0 + i]) {
            if (mism_y < 5) fprintf(stderr, "cfg %d neuron %d frame %d: y %lld expected %lld\n", cfg, n0 + i, f, (long long)yb[i], Y[f][n0 + i]);
            ++mism_y;
          }
        }
#if !defined(__RTL_SIMULATION__) && !defined(SG_COSIM)   // the C model's h_mem is only meaningful in C-sim
        if (cfg == 0 && f < 32)
          for (int n = 0; n < N; ++n)
            for (int k = 0; k < SG_H; ++k) {
              const sg::h_t hv = (sg::h_t)h_mem[n].range((k + 1) * SG_HW - 1, k * SG_HW);
              if ((long long)hv != H[f][n * SG_H + k]) ++mism_h;
            }
#endif
      }
    }
  }
  const bool status_ok = (long long)st == calls;
  printf("h_active %d (SG_H %d, C %d): frames %d, neurons %d, banks %d (decoy differs in %d words): output mismatches %lld, state mismatches (first 32 frames) %lld, status %s (%lld frames)\n",
         ha, SG_H, SG_C, T, N, SG_NBANK, differ, mism_y, mism_h, status_ok ? "ok" : "WRONG", calls);
  pass = pass && mism_y == 0 && mism_h == 0 && status_ok;
  }
#ifdef SG_AXIS
  printf("AXI4-Stream protocol errors (sample count, TLAST, stray beats): %lld\n", axis_errors);
#else
  printf("memory interface errors (y padding lanes, writes past ceil(n/8) words, writes by other commands): %lld\n", axis_errors);
#endif
  pass = pass && axis_errors == 0;
  printf("%s\n", pass ? "RESULT PASS" : "RESULT FAIL");
  return pass ? 0 : 1;
}
