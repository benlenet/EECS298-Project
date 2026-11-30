// A53 (or any CPU) baseline: the bit-exact kernel C++ (hls/src/spikgru_top.cpp, ap_int types) run as ordinary
// software, one RUN_FRAME call per frame for N neurons, timed with std::chrono.
// Before timing, the outputs are checked: every neuron j uses golden neuron j % 24's input; neurons whose golden
// stream has no bank switch and no reset must reproduce the golden outputs exactly (bank 0 throughout).
// Build: g++ -std=c++14 -O3 -DSG_NMAX=<max N> -Iap_include -Isrc bench_kernel.cpp src/spikgru_top.cpp
// usage: ./bench <golden dir> <tag> <frames> <N> [<N> ...]   -> CSV lines on stdout
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "spikgru_core.h"
#ifndef SG_NMAX
#define SG_NMAX 16384
#endif
#define SG_PAYLOAD_TB (3 * SG_H * SG_D + 3 * SG_H * SG_H + 3 * SG_H + SG_H + SG_H + 1)

extern ap_uint<SG_H * SG_HW> h_mem[SG_NMAX];
void spikgru_top(const ap_int<16> *x, ap_uint<16> *y, const ap_int<64> *payload, const ap_uint<8> *nmap,
                 int cmd, int arg, int n_neurons, int h_active, ap_uint<32> *status);
enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3 };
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
    if (!row.empty()) m.push_back(row);
  }
  return m;
}

static ap_int<16> xb[SG_NMAX];
static ap_uint<16> yb[SG_NMAX];
static ap_uint<8> mb[SG_NMAX];
static ap_int<64> pb[SG_PAYLOAD_TB];

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: bench <golden dir> <tag> <frames> <N> [<N> ...]\n"); return 2; }
  const std::string d = argv[1], t = argv[2];
  const int frames = atoi(argv[3]);
  mat X = load(d + "/" + t + "_x.txt"), Y = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
      R = load(d + "/" + t + "_reset.txt"), P = load(d + "/" + t + "_payload.txt");
  const int T = (int)X.size(), G = (int)X[0].size();
  std::vector<int> clean(G, 1);
  for (int f = 0; f < T; ++f)
    for (int n = 0; n < G; ++n)
      if (B[f][n] != 0 || R[f][n] != 0) clean[n] = 0;
  ap_uint<32> st;
  for (int i = 0; i < SG_PAYLOAD_TB; ++i) pb[i] = (ap_int<64>)P[0][i];
  spikgru_top(xb, yb, pb, mb, LOAD_BANK, 0, 0, 0, &st);
  printf("n,frames,p50_ms,p99_ms,max_ms,checked_outputs,mismatches\n");
  for (int a = 4; a < argc; ++a) {
    const int N = atoi(argv[a]);
    if (N > SG_NMAX) { fprintf(stderr, "N %d > SG_NMAX %d\n", N, SG_NMAX); return 2; }
    for (int n = 0; n < N; ++n) { mb[n] = 0; h_mem[n] = 0; }
    spikgru_top(xb, yb, pb, mb, SET_BANKMAP, 0, N, 0, &st);
    std::vector<double> lat;
    long long checked = 0, mism = 0;
    for (int f = 0; f < frames; ++f) {
      const int ft = f % T;
      if (ft == 0 && f > 0) for (int n = 0; n < N; ++n) h_mem[n] = 0;     // restart the stream when the traces wrap
      for (int n = 0; n < N; ++n) xb[n] = (ap_int<16>)X[ft][n % G];
      const auto t0 = std::chrono::steady_clock::now();
      spikgru_top(xb, yb, pb, mb, RUN_FRAME, 0, N, 0, &st);
      const auto t1 = std::chrono::steady_clock::now();
      lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      if (f < T)
        for (int n = 0; n < N; ++n)
          if (clean[n % G]) { ++checked; mism += (long long)yb[n] != Y[ft][n % G]; }
    }
    std::vector<double> s = lat;
    std::sort(s.begin(), s.end());
    const auto pct = [&](double p) { return s[std::min(s.size() - 1, (size_t)(p * (s.size() - 1) + 0.5))]; };
    printf("%d,%d,%.4f,%.4f,%.4f,%lld,%lld\n", N, frames, pct(0.5), pct(0.99), s.back(), checked, mism);
    fflush(stdout);
    if (mism) { fprintf(stderr, "output mismatch at N = %d\n", N); return 1; }
  }
  return 0;
}
