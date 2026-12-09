// Bit-exact testbench for sagru_top (command interface) against the golden vectors of ref/export_golden.py.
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
// Kernel v3 builds (flags of hls/src/sagru_kernel.h; golden tag with SG_NBANK = 8 from ref/export_v3.py):
//   cfg 0 with SG_NBANK > 4: banks 3 .. NBANK-1 are all prefetched at frame 250.
//   cfg 3 (SG_V3_OFFSET)  the N neurons live at kernel addresses BASE .. BASE + N - 1; every frame runs in up to
//          three calls on contiguous subsets whose boundaries change from frame to frame; RESET_STATE and
//          SET_BANKMAP go to the subset with its offset; states are checked at their offset addresses and every
//          neuron outside the range must keep a zero state.
//   cfg 4 / 5 (SG_V3_ENS)  the ensemble stream (_ex / _ey / _eavg / _ereset): cfg 4 runs ens_mode 1 (one input per
//          ROI, three raw outputs), cfg 5 ens_mode 2 (one combined output per ROI) with every tenth frame in mode 1
//          (the history must be kept across the mode change); ROIs start at slot address EB; on some frames the
//          ROIs are split over two calls with offsets; ROI resets clear the states and the history.
// argv[1]: directory of the golden text files (default golden); argv[2]: tag; argv[3]: h_active list (e.g. 16,32;
// 0 = SG_H); argv[4]: number of frames to use (0 = all).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "sagru_core.h"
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
// AXI4-Stream variant (sagru_axis.cpp): this adapter gives it the same call shape as sagru_top. It also checks
// the stream protocol: RUN_FRAME consumes exactly n samples and emits exactly n beats with TLAST only on the last;
// every other command leaves both streams untouched.
#include <ap_axi_sdata.h>
#include <hls_stream.h>
typedef ap_axiu<32, 0, 0, 0> sg_axis_t;
void sagru_axis(hls::stream<sg_axis_t> &in, hls::stream<sg_axis_t> &out, const ap_int<64> *payload,
                  const ap_uint<8> *nmap, int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status);
static long long axis_errors = 0;
static void sagru_call(const ap_int<16> *x, ap_uint<16> *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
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
  sagru_axis(in, out, payload, nmap, cmd, arg, n, h_active, status);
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
// Memory-mapped variant (sagru_top.cpp): x and y are arrays of 128-bit words, 8 neurons per word (neuron 8w + l in
// bits 16l+15 : 16l). This adapter packs and unpacks them and checks the interface: RUN_FRAME must write exactly
// ceil(n/8) words of y with zeros in the lanes past neuron n-1, and no other command may write y (guard words).
typedef ap_uint<128> sg_word_t;
#ifdef SG_V3_WIDEMAP
typedef ap_uint<128> sg_nmap_t;                       // 16 map bytes per word
#else
typedef ap_uint<8> sg_nmap_t;
#endif
void sagru_top(const sg_word_t *x, sg_word_t *y, const ap_int<64> *payload, const sg_nmap_t *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status
#ifdef SG_V3_OFFSET
                 , int n_start
#endif
#ifdef SG_V3_ENS
                 , int ens_mode
#endif
                 );
static long long axis_errors = 0;                     // interface errors (name shared with the stream variant)
static sg_word_t xw[(SG_NMAX + 7) / 8 + 2], yw[(SG_NMAX + 7) / 8 + 2];
// n_start / ens_mode are passed only in builds that have the registers (the callers below are under the same flags).
// In the ensemble modes x holds n / 3 values and (mode 2) y holds n / 3 values.
static void sagru_call(const ap_int<16> *x, ap_uint<16> *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
                         int cmd, int arg, int n, int h_active, ap_uint<32> *status, int n_start = 0, int ens_mode = 0) {
  const int nx = (cmd == RUN_FRAME && ens_mode != 0) ? n / 3 : n, ny = (cmd == RUN_FRAME && ens_mode == 2) ? n / 3 : n;
  const int nw = (ny + 7) / 8;
  sg_word_t guard = 0;
  for (int l = 0; l < 8; ++l) guard.range(16 * l + 15, 16 * l) = 0xA5C3 ^ l;
  for (int w = 0; w <= (n + 7) / 8; ++w) { xw[w] = 0; yw[w] = guard; }
  if (cmd == RUN_FRAME)
    for (int i = 0; i < nx; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)x[i].range(15, 0);
#ifdef SG_V3_WIDEMAP
  static sg_nmap_t mw[(SG_NMAX + 15) / 16 + 2];
  for (int w = 0; w <= (n + 15) / 16; ++w) mw[w] = 0;
  for (int i = 0; i < n; ++i) mw[i / 16].range(8 * (i % 16) + 7, 8 * (i % 16)) = nmap[i];
  const sg_nmap_t *mp = mw;
#else
  const sg_nmap_t *mp = nmap;
#endif
  sagru_top(xw, yw, payload, mp, cmd, arg, n, h_active, status
#ifdef SG_V3_OFFSET
              , n_start
#endif
#ifdef SG_V3_ENS
              , ens_mode
#endif
              );
  if (cmd == RUN_FRAME) {
    for (int i = 0; i < ny; ++i) y[i] = (ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
    for (int i = ny; i < nw * 8; ++i) axis_errors += yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) != 0;
    for (int w = nw; w <= (n + 7) / 8; ++w) axis_errors += yw[w] != guard;
  } else {
    for (int w = 0; w <= (n + 7) / 8; ++w) axis_errors += yw[w] != guard;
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
  sagru_call(xb, yb, pb, mb, LOAD_BANK, dst, 0, H_ACT, &st);
}

int main(int argc, char **argv) {
  const std::string d = argc > 1 ? argv[1] : "golden", t = argc > 2 ? argv[2] : "x";
  mat X = load(d + "/" + t + "_x.txt"), Y = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
      R = load(d + "/" + t + "_reset.txt"), H = load(d + "/" + t + "_h.txt"), P = load(d + "/" + t + "_payload.txt");
  if (X.empty()) { fprintf(stderr, "no input frames\n"); return 2; }
#ifdef SG_V3_ENS
  mat EX = load(d + "/" + t + "_ex.txt"), EY = load(d + "/" + t + "_ey.txt"), EA = load(d + "/" + t + "_eavg.txt"),
      ER = load(d + "/" + t + "_ereset.txt");
#endif
  const int tmax = argc > 4 ? atoi(argv[4]) : 0;              // argv[4]: use only the first tmax frames (co-sim)
  if (tmax > 0 && tmax < (int)X.size()) {
    for (mat *m : {&X, &Y, &B, &R}) m->resize(tmax);
#ifdef SG_V3_ENS
    for (mat *m : {&EX, &EY, &EA, &ER}) m->resize(tmax);
#endif
  }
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
      sagru_call(xb, yb, pb, mb, RESET_STATE, 0, step, H_ACT, &st);
      if (cfg == 0) { load_bank(P, 0, 0); load_bank(P, 1, 1); }
      else for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
      for (int i = 0; i < step; ++i) mb[i] = (ap_uint<8>)B[0][n0 + i];
      sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, step, H_ACT, &st);
      for (int f = 0; f < T; ++f) {
        if (cfg == 0 && f == 100) load_bank(P, 0, 3);            // decoy into the shadow bank
        if (cfg == 0 && f == 200) load_bank(P, 2, 2);            // prefetch
        if (cfg == 0 && f == 250)                                // prefetch overwrites the decoy (and fills banks 4 ..)
          for (int k = 3; k < SG_NBANK; ++k) load_bank(P, k, k);
        bool any_reset = false, any_switch = false;
        for (int i = 0; i < step; ++i) {
          any_reset |= R[f][n0 + i] != 0;
          any_switch |= f > 0 && B[f][n0 + i] != B[f - 1][n0 + i];
        }
        if (any_reset) {
          for (int i = 0; i < step; ++i) mb[i] = R[f][n0 + i] ? 0x80 : 0;
          sagru_call(xb, yb, pb, mb, RESET_STATE, 0, step, H_ACT, &st);
        }
        if (any_switch) {
          for (int i = 0; i < step; ++i) mb[i] = (ap_uint<8>)B[f][n0 + i];
          sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, step, H_ACT, &st);
        }
        for (int i = 0; i < step; ++i) xb[i] = (ap_int<16>)X[f][n0 + i];
        const int gb = (int)B[f][n0];          // global bank for K4 (ignored by the per-neuron build)
#ifdef SG_GLOBAL_BANK
        for (int i = 1; i < step; ++i)
          if (B[f][n0 + i] != gb) { fprintf(stderr, "K4 build needs one bank per call (frame %d)\n", f); return 2; }
#endif
        sagru_call(xb, yb, pb, mb, RUN_FRAME, gb, step, H_ACT, &st);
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
#ifdef SG_V3_OFFSET
  {                                                              // ---- cfg 3: start offset, several passes per frame
    const int BASE = SG_NMAX - N - 3;
    if (BASE < 1) { fprintf(stderr, "cfg 3 needs SG_NMAX >= %d\n", N + 4); return 2; }
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = 0x80;
    sagru_call(xb, yb, pb, mb, RESET_STATE, 0, SG_NMAX, H_ACT, &st);
    for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = (ap_uint<8>)((i * 5 + 1) % SG_NBANK);     // other neurons: arbitrary banks
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, SG_NMAX, H_ACT, &st);
    for (int i = 0; i < N; ++i) mb[i] = (ap_uint<8>)B[0][i];
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, N, H_ACT, &st, BASE);
    for (int f = 0; f < T; ++f) {
      const int s1 = (f * 7) % (N + 1), s2 = s1 + (f * 11) % (N - s1 + 1);
      const int bnd[4] = {0, s1, s2, N};
      for (int q = 0; q < 3; ++q) {
        const int lo = bnd[q], n = bnd[q + 1] - bnd[q];
        if (n <= 0) continue;
        bool any_reset = false, any_switch = false;
        for (int i = 0; i < n; ++i) {
          any_reset |= R[f][lo + i] != 0;
          any_switch |= f > 0 && B[f][lo + i] != B[f - 1][lo + i];
        }
        if (any_reset) {
          for (int i = 0; i < n; ++i) mb[i] = R[f][lo + i] ? 0x80 : 0;
          sagru_call(xb, yb, pb, mb, RESET_STATE, 0, n, H_ACT, &st, BASE + lo);
        }
        if (any_switch) {
          for (int i = 0; i < n; ++i) mb[i] = (ap_uint<8>)B[f][lo + i];
          sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, n, H_ACT, &st, BASE + lo);
        }
        for (int i = 0; i < n; ++i) xb[i] = (ap_int<16>)X[f][lo + i];
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, n, H_ACT, &st, BASE + lo);
        ++calls;
        for (int i = 0; i < n; ++i)
          if ((long long)yb[i] != Y[f][lo + i]) {
            if (mism_y < 5) fprintf(stderr, "cfg 3 neuron %d frame %d: y %lld expected %lld\n", lo + i, f, (long long)yb[i], Y[f][lo + i]);
            ++mism_y;
          }
      }
#if !defined(__RTL_SIMULATION__) && !defined(SG_COSIM)
      if (f < 32)
        for (int n = 0; n < N; ++n)
          for (int k = 0; k < SG_H; ++k) {
            const sg::h_t hv = (sg::h_t)h_mem[BASE + n].range((k + 1) * SG_HW - 1, k * SG_HW);
            if ((long long)hv != H[f][n * SG_H + k]) ++mism_h;
          }
#endif
    }
#if !defined(__RTL_SIMULATION__) && !defined(SG_COSIM)
    for (int i = 0; i < SG_NMAX; ++i)                            // nothing outside the range may have been touched
      if ((i < BASE || i >= BASE + N) && h_mem[i] != 0) ++mism_h;
#endif
  }
#endif
#ifdef SG_V3_ENS
  for (int cfg = 4; cfg <= 5; ++cfg) {                           // ---- cfg 4 / 5: ensemble modes
    const int NR = (int)EX[0].size(), EB = 6;                    // ROI r at slot addresses EB + 3r ..
    if (EB + 3 * NR > SG_NMAX) { fprintf(stderr, "ensemble stream does not fit SG_NMAX\n"); return 2; }
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = 0x80;
    sagru_call(xb, yb, pb, mb, RESET_STATE, 0, SG_NMAX, H_ACT, &st);
    for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
    for (int i = 0; i < 3 * NR; ++i) mb[i] = (ap_uint<8>)(1 + i % 3);
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, 3 * NR, H_ACT, &st, EB);
    for (int f = 0; f < T; ++f) {
      const int mode = (cfg == 4 || f % 10 == 9) ? 1 : 2;
      const int split = (f % 3 == 1) ? 1 + f % (NR - 1) : NR;    // two calls on some frames
      const int bnd[3] = {0, split, NR};
      for (int q = 0; q < 2; ++q) {
        const int lo = bnd[q], nr = bnd[q + 1] - bnd[q];
        if (nr <= 0) continue;
        bool any_reset = false;
        for (int r = 0; r < nr; ++r) any_reset |= ER[f][lo + r] != 0;
        if (any_reset) {
          for (int i = 0; i < 3 * nr; ++i) mb[i] = ER[f][lo + i / 3] ? 0x80 : 0;
          sagru_call(xb, yb, pb, mb, RESET_STATE, 0, 3 * nr, H_ACT, &st, EB + 3 * lo);
        }
        for (int r = 0; r < nr; ++r) xb[r] = (ap_int<16>)EX[f][lo + r];
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, 3 * nr, H_ACT, &st, EB + 3 * lo, mode);
        ++calls;
        const int ny = mode == 2 ? nr : 3 * nr;
        for (int i = 0; i < ny; ++i) {
          const long long e = mode == 2 ? EA[f][lo + i] : EY[f][3 * lo + i];
          if ((long long)yb[i] != e) {
            if (mism_y < 5) fprintf(stderr, "cfg %d mode %d value %d frame %d: y %lld expected %lld\n", cfg, mode, 3 * lo + i, f, (long long)yb[i], e);
            ++mism_y;
          }
        }
      }
    }
  }
#endif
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
