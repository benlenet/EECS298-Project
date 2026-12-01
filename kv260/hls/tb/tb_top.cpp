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
#include <algorithm>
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
#ifdef SG_LANES                                   // lane kernel (sagru_lanes.cpp): address a at lane a & 1, row a >> 1
extern ap_uint<SG_H * SG_HW> h_mem_l[SG_LANES][(SG_NMAX + 1) / 2];
#define SG_HMEM(a) h_mem_l[(a) & 1][(a) >> 1]
#else
extern ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];
#define SG_HMEM(a) h_mem[a]
#endif
#endif
enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3, NOP = 4, SERVE = 5, SERVE_RESET = 6, LOAD_READOUT = 7 };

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
#if defined(SG_V3_ENS) || defined(SG_BUILD_ID)
                 , int ens_mode
#endif
#ifdef SG_BUILD_ID
                 , ap_uint<32> *build_id
#endif
#ifdef SG_V4_SERVE
                 , ap_uint<32> released, int chunk_n, int clk_auto, ap_uint<32> *done, volatile ap_uint<1> *want_fast
#endif
#ifdef SG_V4_READOUT
                 , int ro_mode, ap_uint<32> *ro_dec, ap_int<64> *ro_sum0, ap_int<64> *ro_sum1, ap_int<64> *ro_sum2, ap_int<64> *ro_sum3
#endif
#ifdef SG_V4_DDR
                 , const sg_word_t *st_r, sg_word_t *st_w, int ddr_mode, ap_uint<32> *late
#endif
                 );
// kernel v4 registers as the host would hold them (cfg 6 and 7 set them; everywhere else they are zero = off)
#ifdef SG_V4_SERVE
static ap_uint<32> tb_released = 0, tb_done = 0;
static int tb_chunk_n = 0, tb_clk_auto = 0;
static ap_uint<1> tb_want_fast = 0;
#endif
#ifdef SG_V4_READOUT
static int tb_ro_mode = 0;
static ap_uint<32> tb_ro_dec = 0;
static ap_int<64> tb_ro_sum[4];
#endif
#ifdef SG_V4_DDR
static sg_word_t tb_st[2 * SG_NMAX + 16];             // the DDR state buffer of the test: two words per slot
static int tb_ddr_mode = 0;
static ap_uint<32> tb_late = 0;
#endif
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
#ifdef SG_BUILD_ID
  ap_uint<32> build_id = 0;
#endif
  sagru_top(xw, yw, payload, mp, cmd, arg, n, h_active, status
#ifdef SG_V3_OFFSET
              , n_start
#endif
#if defined(SG_V3_ENS) || defined(SG_BUILD_ID)
              , ens_mode
#endif
#ifdef SG_BUILD_ID
              , &build_id
#endif
#ifdef SG_V4_SERVE
              , tb_released, tb_chunk_n, tb_clk_auto, &tb_done, &tb_want_fast
#endif
#ifdef SG_V4_READOUT
              , tb_ro_mode, &tb_ro_dec, &tb_ro_sum[0], &tb_ro_sum[1], &tb_ro_sum[2], &tb_ro_sum[3]
#endif
#ifdef SG_V4_DDR
              , tb_st, tb_st, tb_ddr_mode, &tb_late
#endif
              );
#ifdef SG_BUILD_ID
  axis_errors += build_id != (ap_uint<32>)SG_BUILD_ID;          // every call must leave the build ID in its register
#endif
  if (cmd == RUN_FRAME) {
    for (int i = 0; i < ny; ++i) y[i] = (ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
    for (int i = ny; i < nw * 8; ++i) axis_errors += yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) != 0;
    for (int w = nw; w <= (n + 7) / 8; ++w) axis_errors += yw[w] != guard;
  } else {
    for (int w = 0; w <= (n + 7) / 8; ++w) axis_errors += yw[w] != guard;
  }
}
#endif

#if !defined(SG_AXIS) && (defined(SG_V4_SERVE) || defined(SG_V4_READOUT))
static ap_uint<32> st;
static ap_int<64> pb_dummy[4];
static sg_nmap_t mw_dummy[4];
// The kernel on the word buffers xw / yw exactly as the caller prepared them (whole-frame buffers for SG_SERVE).
static void top_call(int cmd, int arg, int n, int n_start) {
  ap_uint<32> build_id = 0;
  sagru_top(xw, yw, pb_dummy, mw_dummy, cmd, arg, n, 0, &st, n_start, 0, &build_id
#ifdef SG_V4_SERVE
              , tb_released, tb_chunk_n, tb_clk_auto, &tb_done, &tb_want_fast
#endif
#ifdef SG_V4_READOUT
              , tb_ro_mode, &tb_ro_dec, &tb_ro_sum[0], &tb_ro_sum[1], &tb_ro_sum[2], &tb_ro_sum[3]
#endif
#ifdef SG_V4_DDR
              , tb_st, tb_st, tb_ddr_mode, &tb_late
#endif
              );
  axis_errors += build_id != (ap_uint<32>)SG_BUILD_ID;
}
#define SG_TB_ST_DEFINED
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

#ifndef SG_TB_ST_DEFINED
static ap_uint<32> st;
#endif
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
              const sg::h_t hv = (sg::h_t)SG_HMEM(n).range((k + 1) * SG_HW - 1, k * SG_HW);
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
            const sg::h_t hv = (sg::h_t)SG_HMEM(BASE + n).range((k + 1) * SG_HW - 1, k * SG_HW);
            if ((long long)hv != H[f][n * SG_H + k]) ++mism_h;
          }
#endif
    }
#if !defined(__RTL_SIMULATION__) && !defined(SG_COSIM)
    for (int i = 0; i < SG_NMAX; ++i)                            // nothing outside the range may have been touched
      if ((i < BASE || i >= BASE + N) && SG_HMEM(i) != 0) ++mism_h;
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
#ifdef SG_V4_SERVE
  {                                                              // ---- cfg 6: doorbell streaming (SG_SERVE)
    // 20 neurons at kernel addresses BASE..: chunks of 8, 8 and 4. The host side is emulated by moving `released`
    // in different patterns; before every release an idle call must change nothing. The counters start just below
    // 2^32, so they wrap during the test; clk_auto alternates per frame.
    const int BASE = 16, N6 = N - 4, CN = 8, K6 = (N6 + CN - 1) / CN;
    if (BASE + N > SG_NMAX || N6 <= 2 * CN) { fprintf(stderr, "cfg 6 needs SG_NMAX >= %d and more than %d neurons\n", BASE + N, 2 * CN + 4); return 2; }
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = 0x80;
    sagru_call(xb, yb, pb, mb, RESET_STATE, 0, SG_NMAX, H_ACT, &st);
    for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
    for (int i = 0; i < N6; ++i) mb[i] = (ap_uint<8>)B[0][i];
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, N6, H_ACT, &st, BASE);
    tb_released = 0xFFFFFFF0u;
    tb_chunk_n = CN;
    sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
    if (tb_done != tb_released) { fprintf(stderr, "cfg 6: SERVE_RESET did not set done\n"); ++mism_y; }
    sg_word_t guard = 0;
    for (int l = 0; l < 8; ++l) guard.range(16 * l + 15, 16 * l) = 0xA5C3 ^ l;
    const int NW = (N6 + 7) / 8;
    for (int f = 0; f < T; ++f) {
      tb_clk_auto = f & 1;
      bool any_reset = false, any_switch = false;
      for (int i = 0; i < N6; ++i) { any_reset |= R[f][i] != 0; any_switch |= f > 0 && B[f][i] != B[f - 1][i]; }
      if (any_reset) {
        for (int i = 0; i < N6; ++i) mb[i] = R[f][i] ? 0x80 : 0;
        sagru_call(xb, yb, pb, mb, RESET_STATE, 0, N6, H_ACT, &st, BASE);
      }
      if (any_switch) {
        for (int i = 0; i < N6; ++i) mb[i] = (ap_uint<8>)B[f][i];
        sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, N6, H_ACT, &st, BASE);
      }
      for (int w = 0; w <= NW; ++w) { xw[w] = 0; yw[w] = guard; }
      for (int i = 0; i < N6; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)(unsigned short)(short)X[f][i];
      int rel = 0;
      while (rel < K6) {
        const int pat = f % 4;
        const int step = pat == 0 ? K6 : pat == 1 ? 1 : pat == 2 ? (rel == 0 ? 2 : K6 - rel) : (rel == 0 ? 1 : K6 - rel);
        const ap_uint<32> d0 = tb_done, s0 = st;
        top_call(SERVE, K6, N6, BASE);                           // nothing new released: an idle call
        if (tb_done != d0 || st != s0 || tb_want_fast != (ap_uint<1>)(tb_clk_auto ? 0 : 1)) { if (mism_y < 5) fprintf(stderr, "cfg 6 frame %d: idle call changed something\n", f); ++mism_y; }
        for (int w = (std::min(rel * CN, N6) + 7) / 8; w <= NW; ++w) axis_errors += yw[w] != guard;
        tb_released += step;
        rel += step;
        top_call(SERVE, K6, N6, BASE);
        if (tb_done != tb_released || tb_want_fast != (ap_uint<1>)(tb_clk_auto ? 0 : 1)) { if (mism_y < 5) fprintf(stderr, "cfg 6 frame %d: done %u released %u\n", f, (unsigned)tb_done, (unsigned)tb_released); ++mism_y; }
        for (int w = (std::min(rel * CN, N6) + 7) / 8; w <= NW; ++w) axis_errors += yw[w] != guard;   // nothing past the released chunks
      }
      ++calls;                                                   // the status register counts one frame
      if ((long long)st != calls) { if (mism_y < 5) fprintf(stderr, "cfg 6 frame %d: status %lld, expected %lld\n", f, (long long)st, calls); ++mism_y; }
      for (int i = 0; i < N6; ++i) {
        const long long v = (long long)(ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
        if (v != Y[f][i]) {
          if (mism_y < 5) fprintf(stderr, "cfg 6 neuron %d frame %d: y %lld expected %lld\n", i, f, v, Y[f][i]);
          ++mism_y;
        }
      }
      for (int i = N6; i < NW * 8; ++i) axis_errors += yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) != 0;
    }
    tb_clk_auto = 0;
  }
#endif
#ifdef SG_V4_READOUT
  {                                                              // ---- cfg 7: fused readout
    // Weights from a small generator (the full int8 range), loaded in two calls with junk in the upper payload halves.
    // Per frame, in turn: one call (accumulate + clear); two calls (the second accumulates on); no y output; and,
    // in SG_V4_SERVE builds, three served chunks (the registers may change only at the end of the frame), otherwise
    // readout off (the registers must stay as they are).
    const int BASE = 8;
    if (BASE + N > SG_NMAX) { fprintf(stderr, "cfg 7 needs SG_NMAX >= %d\n", BASE + N); return 2; }
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = 0x80;
    sagru_call(xb, yb, pb, mb, RESET_STATE, 0, SG_NMAX, H_ACT, &st);
    for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
    for (int i = 0; i < N; ++i) mb[i] = (ap_uint<8>)B[0][i];
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, N, H_ACT, &st, BASE);
    std::vector<int> wt(N * 4);
    unsigned s = 12345u;
    for (int i = 0; i < N * 4; ++i) { s = s * 1664525u + 1013904223u; wt[i] = (int)((s >> 24) & 0xff) - 128; }
    wt[0] = -128; wt[1] = 127;
    const int n1 = 10;
    for (int part = 0; part < 2; ++part) {
      const int lo = part ? n1 : 0, cnt = part ? N - n1 : n1;
      for (int i = 0; i < cnt; ++i) {
        ap_int<64> v = 0;
        for (int r = 0; r < 4; ++r) v.range(8 * r + 7, 8 * r) = (ap_uint<8>)(wt[(lo + i) * 4 + r] & 0xff);
        v.range(63, 32) = 0xDEADBEEFu;
        pb[i] = v;
      }
      sagru_call(xb, yb, pb, mb, LOAD_READOUT, 0, cnt, H_ACT, &st, BASE + lo);
    }
    sg_word_t guard = 0;
    for (int l = 0; l < 8; ++l) guard.range(16 * l + 15, 16 * l) = 0xA5C3 ^ l;
    for (int f = 0; f < T; ++f) {
      bool any_reset = false, any_switch = false;
      for (int i = 0; i < N; ++i) { any_reset |= R[f][i] != 0; any_switch |= f > 0 && B[f][i] != B[f - 1][i]; }
      tb_ro_mode = 0;
      if (any_reset) {
        for (int i = 0; i < N; ++i) mb[i] = R[f][i] ? 0x80 : 0;
        sagru_call(xb, yb, pb, mb, RESET_STATE, 0, N, H_ACT, &st, BASE);
      }
      if (any_switch) {
        for (int i = 0; i < N; ++i) mb[i] = (ap_uint<8>)B[f][i];
        sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, N, H_ACT, &st, BASE);
      }
      long long ref[4] = {0, 0, 0, 0};
      for (int i = 0; i < N; ++i) for (int r = 0; r < 4; ++r) ref[r] += (long long)wt[i * 4 + r] * Y[f][i];
      const ap_uint<32> dec0 = tb_ro_dec;
      const ap_int<64> sum0 = tb_ro_sum[0];
      const int mode = f % 4;
      bool expect_new = true, check_y = true;
      if (mode == 0) {
        for (int i = 0; i < N; ++i) xb[i] = (ap_int<16>)X[f][i];
        tb_ro_mode = 3;
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, N, H_ACT, &st, BASE);
        ++calls;
      } else if (mode == 1) {
        const int s1 = 1 + (f * 5) % (N - 1);
        for (int i = 0; i < s1; ++i) xb[i] = (ap_int<16>)X[f][i];
        tb_ro_mode = 3;
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, s1, H_ACT, &st, BASE);
        for (int i = 0; i < s1; ++i) if ((long long)yb[i] != Y[f][i]) ++mism_y;
        for (int i = s1; i < N; ++i) xb[i - s1] = (ap_int<16>)X[f][i];
        tb_ro_mode = 1;
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, N - s1, H_ACT, &st, BASE + s1);
        for (int i = s1; i < N; ++i) if ((long long)yb[i - s1] != Y[f][i]) ++mism_y;
        calls += 2;
        check_y = false;
      } else if (mode == 2) {
        for (int w = 0; w <= (N + 7) / 8; ++w) { xw[w] = 0; yw[w] = guard; }
        for (int i = 0; i < N; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)(unsigned short)(short)X[f][i];
        tb_ro_mode = 7;
        top_call(RUN_FRAME, 0, N, BASE);
        ++calls;
        for (int w = 0; w <= (N + 7) / 8; ++w) axis_errors += yw[w] != guard;      // no y output at all
        check_y = false;
      } else {
#ifdef SG_V4_SERVE
        const int CN = 8, K7 = (N + CN - 1) / CN;
        tb_chunk_n = CN;
        sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
        for (int w = 0; w <= (N + 7) / 8; ++w) { xw[w] = 0; yw[w] = guard; }
        for (int i = 0; i < N; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)(unsigned short)(short)X[f][i];
        tb_ro_mode = 1;
        for (int j = 0; j < K7; ++j) {
          tb_released += 1;
          top_call(SERVE, K7, N, BASE);
          if (j < K7 - 1 && (tb_ro_dec != dec0 || tb_ro_sum[0] != sum0)) { if (mism_y < 5) fprintf(stderr, "cfg 7 frame %d: readout registers written before the end of the frame\n", f); ++mism_y; }
        }
        ++calls;
        for (int i = 0; i < N; ++i) {
          const long long v = (long long)(ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
          if (v != Y[f][i]) ++mism_y;
        }
        check_y = false;
#else
        for (int i = 0; i < N; ++i) xb[i] = (ap_int<16>)X[f][i];
        tb_ro_mode = 0;
        sagru_call(xb, yb, pb, mb, RUN_FRAME, 0, N, H_ACT, &st, BASE);
        ++calls;
        expect_new = false;
#endif
      }
      if (check_y)
        for (int i = 0; i < N; ++i)
          if ((long long)yb[i] != Y[f][i]) {
            if (mism_y < 5) fprintf(stderr, "cfg 7 neuron %d frame %d: y %lld expected %lld\n", i, f, (long long)yb[i], Y[f][i]);
            ++mism_y;
          }
      if (expect_new) {
        unsigned dref = 0;
        bool ok = true;
        for (int r = 0; r < 4; ++r) { ok = ok && (long long)tb_ro_sum[r] == ref[r]; dref |= (ref[r] > 0 ? 1u : 0u) << r; }
        ok = ok && (unsigned)(tb_ro_dec & 0xf) == dref && (long long)(tb_ro_dec >> 8) == ((long long)st & 0xffffff);
        if (!ok) {
          if (mism_y < 5) fprintf(stderr, "cfg 7 frame %d mode %d: readout sum0 %lld expected %lld, dec 0x%x expected 0x%x\n", f, mode,
                                  (long long)tb_ro_sum[0], ref[0], (unsigned)tb_ro_dec, dref);
          ++mism_y;
        }
      } else if (tb_ro_dec != dec0 || tb_ro_sum[0] != sum0) {
        ++mism_y;
      }
    }
    tb_ro_mode = 0;
  }
#endif
#ifdef SG_V4_DDR
  {                                                              // ---- cfg 8: the state in DDR, the on-chip memory as a cache
    // All N neurons in chunks of 8 (3 chunks per frame). The on-chip state memory is filled with junk first, so
    // nothing may depend on it. tb_st plays the DDR buffer. Per frame, in turn: every chunk released after an idle
    // call (no chunk may be counted late); all chunks released at once (every chunk after the first is late);
    // mixed. During the first 32 frames the kernel is flushed after each frame and the records are compared with
    // the golden states; afterwards it runs on across frame boundaries. Resets and bank changes go into the records.
    const int CN = 8, K8 = (N + CN - 1) / CN, NW = (N + 7) / 8;
    if (SG_NMAX / 2 < CN || 2 * N + 8 > (int)(sizeof(tb_st) / sizeof(tb_st[0]))) { fprintf(stderr, "cfg 8 does not fit\n"); return 2; }
    for (int k = 0; k < SG_NBANK; ++k) load_bank(P, k, k);
#if !defined(__RTL_SIMULATION__) && !defined(SG_COSIM)
    for (int i = 0; i < SG_NMAX; ++i) h_mem[i] = ~(ap_uint<SG_H * SG_HW>)0;
#endif
    for (int i = 0; i < SG_NMAX; ++i) mb[i] = (ap_uint<8>)(i % SG_NBANK);                        // junk bank map on chip as well
    sagru_call(xb, yb, pb, mb, SET_BANKMAP, 0, SG_NMAX, H_ACT, &st);
    const sg_word_t junk = ~(sg_word_t)0 >> 7;
    for (int i = 0; i < 2 * N + 8; ++i) tb_st[i] = junk;                                         // words past the records must stay
    auto rec_set = [&](int i, bool zero_state, int bank) {
      if (zero_state) { tb_st[2 * i] = 0; tb_st[2 * i + 1].range(63, 0) = 0; }
      tb_st[2 * i + 1].range(127, 64) = (ap_uint<64>)bank;
    };
    for (int i = 0; i < N; ++i) rec_set(i, true, (int)B[0][i]);
    tb_ddr_mode = 1;
    tb_chunk_n = CN;
    tb_clk_auto = 1;
    sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
    sg_word_t guard = 0;
    for (int l = 0; l < 8; ++l) guard.range(16 * l + 15, 16 * l) = 0xA5C3 ^ l;
    long long late_expected = 0;
    for (int f = 0; f < T; ++f) {
      bool any_reset = false, any_switch = false;
      for (int i = 0; i < N; ++i) { any_reset |= R[f][i] != 0; any_switch |= f > 0 && B[f][i] != B[f - 1][i]; }
      if (any_reset || any_switch) {                             // the host stops, flushes, edits the records
        if (f >= 32) { top_call(SERVE, K8, N, 0); top_call(SERVE, K8, N, 0); }   // let the kernel prefetch first: the reset must forget it
        sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
        late_expected = 0;
        for (int i = 0; i < N; ++i) rec_set(i, R[f][i] != 0, (int)B[f][i]);
      }
      for (int w = 0; w <= NW; ++w) { xw[w] = 0; yw[w] = guard; }
      for (int i = 0; i < N; ++i) xw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8)) = (ap_uint<16>)(unsigned short)(short)X[f][i];
      const int pat = f % 3;
      int rel = 0;
      while (rel < K8) {
        const int step = pat == 1 ? K8 : 1;
        if (pat != 1 || rel == 0) {                              // prefetch (if still due), then an idle call, then release
          top_call(SERVE, K8, N, 0);
          top_call(SERVE, K8, N, 0);
          if (tb_want_fast != 0) { if (mism_y < 5) fprintf(stderr, "cfg 8 frame %d: clock request left on after an idle call\n", f); ++mism_y; }
        }
        tb_released += step;
        rel += step;
        if (pat == 1) late_expected += K8 - 1;
        if (pat == 2 && rel == 2) { tb_released += 1; rel += 1; late_expected += 1; }    // chunks 2 and 3 together
        int guard_calls = 0;
        while (tb_done != tb_released && guard_calls++ < 4 * K8 + 4) top_call(SERVE, K8, N, 0);
        if (tb_done != tb_released) { if (mism_y < 5) fprintf(stderr, "cfg 8 frame %d: chunks not served\n", f); ++mism_y; }
      }
      ++calls;
      if ((long long)st != calls || (long long)tb_late != late_expected) {
        if (mism_y < 5) fprintf(stderr, "cfg 8 frame %d: status %lld (expected %lld), late %lld (expected %lld)\n", f, (long long)st, calls, (long long)tb_late, late_expected);
        ++mism_y;
      }
      for (int i = 0; i < N; ++i) {
        const long long v = (long long)(ap_uint<16>)yw[i / 8].range(16 * (i % 8) + 15, 16 * (i % 8));
        if (v != Y[f][i]) {
          if (mism_y < 5) fprintf(stderr, "cfg 8 neuron %d frame %d: y %lld expected %lld\n", i, f, v, Y[f][i]);
          ++mism_y;
        }
      }
      axis_errors += yw[NW] != guard;
      if (f < 32) {                                              // flush and compare the records with the golden states
        sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
        late_expected = 0;
        for (int n = 0; n < N; ++n) {
          ap_uint<192> rec;
          rec.range(127, 0) = tb_st[2 * n];
          rec.range(191, 128) = tb_st[2 * n + 1].range(63, 0);
          for (int k = 0; k < SG_H; ++k) {
            const sg::h_t hv = (sg::h_t)rec.range((k + 1) * SG_HW - 1, k * SG_HW);
            if ((long long)hv != H[f][n * SG_H + k]) ++mism_h;
          }
          if ((long long)tb_st[2 * n + 1].range(127, 64) != B[f][n]) ++mism_h;
        }
      }
    }
    sagru_call(xb, yb, pb, mb, SERVE_RESET, 0, 0, H_ACT, &st);
    for (int i = 2 * N; i < 2 * N + 8; ++i) axis_errors += tb_st[i] != junk;                     // nothing written past the records
    tb_ddr_mode = 0;
    tb_clk_auto = 0;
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
