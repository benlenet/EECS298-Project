// Compiled CPU baseline: float32 streaming GRU (PyTorch equations, relu readout) in plain C++, for the KV260's A53
// (or any CPU). One frame = one step for all N neurons; optional OpenMP over neurons. libm expf/tanhf, no fast-math,
// so the output matches the float64 reference to float32 rounding.
// Input files (sw/baselines/export_cpu_bench.py): model.txt (H, then W_ih[3H], W_hh[3H*H] row-major, b_ih[3H],
// b_hh[3H], w_o[H], b_o), x.txt (T rows x 24 neurons), yref.txt (T x 24, float64 reference outputs).
// Build: g++ -std=c++14 -O3 -mcpu=cortex-a53 [-fopenmp] gru_cpu.cpp -o gru_cpu
// usage: ./gru_cpu <dir> <frames> <threads> <N> [<N> ...]   -> CSV on stdout
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static std::vector<std::vector<double>> load(const std::string &f) {
  std::vector<std::vector<double>> m;
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::vector<double> r;
    double v;
    while (ss >> v) r.push_back(v);
    if (!r.empty()) m.push_back(r);
  }
  return m;
}

struct Model {
  int H;
  std::vector<float> wi, whh, bi, bh, wo;
  float bo;
};

static Model load_model(const std::string &f) {
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  Model m;
  in >> m.H;
  const int G = 3 * m.H;
  auto rd = [&](std::vector<float> &v, int n) { v.resize(n); for (auto &e : v) in >> e; };
  rd(m.wi, G); rd(m.whh, G * m.H); rd(m.bi, G); rd(m.bh, G); rd(m.wo, m.H);
  in >> m.bo;
  if (!in) { fprintf(stderr, "model file too short\n"); exit(2); }
  return m;
}

// one step for neurons [0, N): h (N x H, row per neuron), x (N), y (N)
static void step(const Model &m, std::vector<float> &h, const float *x, float *y, int N) {
  const int H = m.H, G = 3 * H;
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n) {
    float gh[96], hn[32];                   // H <= 32
    float *hv = &h[(size_t)n * H];
    for (int g = 0; g < G; ++g) {
      float s = m.bh[g];
      const float *w = &m.whh[(size_t)g * H];
      for (int j = 0; j < H; ++j) s += w[j] * hv[j];
      gh[g] = s;
    }
    float o = m.bo;
    for (int i = 0; i < H; ++i) {
      const float r = 1.0f / (1.0f + expf(-(m.wi[i] * x[n] + m.bi[i] + gh[i])));
      const float z = 1.0f / (1.0f + expf(-(m.wi[H + i] * x[n] + m.bi[H + i] + gh[H + i])));
      const float nn = tanhf(m.wi[2 * H + i] * x[n] + m.bi[2 * H + i] + r * gh[2 * H + i]);
      hn[i] = nn + z * (hv[i] - nn);
    }
    for (int i = 0; i < H; ++i) { hv[i] = hn[i]; o += m.wo[i] * hn[i]; }
    y[n] = o > 0.0f ? o : 0.0f;
  }
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: gru_cpu <dir> <frames> <threads> <N> [<N> ...]\n"); return 2; }
  const std::string d = argv[1];
  const int frames = atoi(argv[2]), threads = atoi(argv[3]);
#ifdef _OPENMP
  omp_set_num_threads(threads);
#else
  if (threads != 1) { fprintf(stderr, "built without OpenMP: threads must be 1\n"); return 2; }
#endif
  const Model m = load_model(d + "/model.txt");
  if (m.H > 32) { fprintf(stderr, "H > 32 not supported\n"); return 2; }
  const auto X = load(d + "/x.txt"), Yr = load(d + "/yref.txt");
  const int T = (int)X.size(), G0 = (int)X[0].size();
  // check against the float64 reference on the 24 traces
  std::vector<float> h((size_t)G0 * m.H, 0.0f), xb(G0), yb(G0);
  double err = 0;
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < G0; ++n) xb[n] = (float)X[t][n];
    step(m, h, xb.data(), yb.data(), G0);
    for (int n = 0; n < G0; ++n) err = std::max(err, std::fabs(yb[n] - Yr[t][n]));
  }
  printf("n,frames,threads,p50_ms,p99_ms,max_ms,check_max_abs_err\n");
  if (err > 1e-3) { fprintf(stderr, "output check failed: max |dy| %g\n", err); return 1; }
  for (int a = 4; a < argc; ++a) {
    const int N = atoi(argv[a]);
    std::vector<float> hN((size_t)N * m.H, 0.0f), x(N), y(N);
    std::vector<double> lat;
    for (int f = 0; f < frames + 30; ++f) {
      const int t = f % T;
      for (int n = 0; n < N; ++n) x[n] = (float)X[t][n % G0];
      const auto t0 = std::chrono::steady_clock::now();
      step(m, hN, x.data(), y.data(), N);
      const auto t1 = std::chrono::steady_clock::now();
      if (f >= 30) lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(lat.begin(), lat.end());
    const auto pct = [&](double p) { return lat[std::min(lat.size() - 1, (size_t)(p * (lat.size() - 1) + 0.5))]; };
    printf("%d,%d,%d,%.4f,%.4f,%.4f,%.2e\n", N, frames, threads, pct(0.5), pct(0.99), lat.back(), err);
    fflush(stdout);
  }
  return 0;
}
