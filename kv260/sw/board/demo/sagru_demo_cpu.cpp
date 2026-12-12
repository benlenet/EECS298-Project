// Live demo, CPU version: the same replay as sagru_demo.cpp (the KV260 host), computed on this computer's CPU.
//
// Every one of the N neuron slots replays a held-out CASCADE recording (export_demo.py) at a paced 30 Hz. Each frame
// runs one GRU step for all N slots with the paper's CPU baseline arithmetic (sw/baselines/gru_cpu.cpp: float32,
// PyTorch equations, libm expf / tanhf, no fast-math), parallel over neurons with OpenMP. Every output of every
// frame is checked against the float64 reference of the same model (export_demo_cpu.py); the FPGA is checked
// against the bit-exact integer model instead. One UDP packet per frame goes to demo_plot.py, as on the board.
//
// Commands from demo_plot.py (one byte, UDP port + 1), applied between frames:
//   'b'  move showcase slots 4 and 5 (GCaMP8 cells) between bank 0 (generalist) and bank 1 (GCaMP8 bank); the
//        hidden states are kept; those two slots are left out of the check until the next pass
//   't'  cycle the thread count: all hardware threads, 8, 4, 2, 1, then all again (only counts below the maximum)
//   'q'  stop
//
// Phases, timed like the board's: in = gather the frame's N inputs, run = the GRU step for all N, out = copy the N
// rates to the output buffer; e2e = in + run + out. A frame is late if it finishes more than 33.3 ms after it was
// due; if the CPU falls more than one frame behind, the frames it cannot start are counted as dropped.
//
// Build (MinGW-w64 g++ on Windows, or g++ on Linux):
//   g++ -O3 -march=native -std=c++17 -fopenmp sagru_demo_cpu.cpp -o sagru_demo_cpu [-lws2_32 -lwinmm on Windows]
// Run:
//   sagru_demo_cpu <demo dir> [host 127.0.0.1] [port 5005] [threads 0=all] [neurons 0=as exported] [frames 0=forever]
// At exit it prints p50 / p99 of every phase and the check totals and writes demo_cpu_log.csv (one row per frame).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <timeapi.h>
typedef int socklen_t;
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

typedef std::chrono::steady_clock clk;
typedef clk::time_point tp;
static inline tp now() { return clk::now(); }
static inline double us(tp a, tp b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static volatile std::sig_atomic_t stop_flag = 0;

template <class T> static std::vector<T> load_bin(const std::string &f, size_t n, size_t skip_bytes = 0) {
  std::vector<T> v(n);
  FILE *fh = fopen(f.c_str(), "rb");
  if (!fh || fseek(fh, (long)skip_bytes, SEEK_SET) != 0 || fread(v.data(), sizeof(T), n, fh) != n) {
    fprintf(stderr, "cannot read %zu values from %s\n", n, f.c_str());
    exit(2);
  }
  fclose(fh);
  return v;
}

struct Model {
  int H;
  std::vector<float> wi, whh, bi, bh, wo;
  float bo;
};

static std::vector<Model> load_models(const std::string &f, float &x_scale) {
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s (run export_demo_cpu.py first)\n", f.c_str()); exit(2); }
  if (!(in >> x_scale) || !(x_scale > 0)) { fprintf(stderr, "%s: no input scale\n", f.c_str()); exit(2); }
  std::vector<Model> ms;
  Model m;
  while (in >> m.H) {
    const int G = 3 * m.H;
    auto rd = [&](std::vector<float> &v, int n) { v.resize(n); for (auto &e : v) in >> e; };
    rd(m.wi, G); rd(m.whh, G * m.H); rd(m.bi, G); rd(m.bh, G); rd(m.wo, m.H);
    in >> m.bo;
    if (!in || m.H > 32) { fprintf(stderr, "bad model in %s\n", f.c_str()); exit(2); }
    ms.push_back(m);
  }
  if (ms.size() < 2) { fprintf(stderr, "%s needs two banks\n", f.c_str()); exit(2); }
  return ms;
}

// One GRU step for every slot. The per-neuron arithmetic is gru_cpu.cpp's step(), with the bank chosen per slot.
static void step(const std::vector<Model> &ms, const uint8_t *bank, float *h, const float *x, float *y, int N) {
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n) {
    const Model &m = ms[bank[n]];
    const int H = m.H, G = 3 * H;
    float gh[96], hn[32];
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

static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

static void sleep_until(tp t) {                       // coarse sleep, then spin for the last 1.5 ms (Windows timers)
  for (;;) {
    const double left = us(now(), t);
    if (left <= 0) return;
    if (left > 2000) std::this_thread::sleep_for(std::chrono::microseconds((long long)(left - 1500)));
  }
}

static void set_threads(int n) {
#ifdef _OPENMP
  omp_set_num_threads(n);
#else
  (void)n;
#endif
}

#pragma pack(push, 1)
struct Packet {                                       // little-endian, read by demo_plot.py (magic "SAGC")
  uint32_t magic, frame, t, pass;
  float in_us, run_us, out_us, e2e_us, map_us;
  uint64_t checked, mismatches;
  uint32_t n_slots, k;
  uint8_t bank[8];
  float y[8];                                         // spikes per frame
  uint32_t threads, late, dropped;
  float max_err;
};
#pragma pack(pop)

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: sagru_demo_cpu <demo dir> [host] [port] [threads] [neurons] [frames]\n"); return 2; }
  const std::string dir = argv[1];
  const char *host = argc > 2 ? argv[2] : "127.0.0.1";
  const int port = argc > 3 ? atoi(argv[3]) : 5005;
#ifdef _OPENMP
  const int hw = omp_get_num_procs();
#else
  const int hw = 1;
#endif
  int threads = argc > 4 && atoi(argv[4]) > 0 ? std::min(atoi(argv[4]), hw) : hw;
  const long frames_max = argc > 6 ? atol(argv[6]) : 0;
  std::signal(SIGINT, [](int) { stop_flag = 1; });

  int T, M, N0, K;
  std::ifstream mf(dir + "/demo_meta.txt");
  if (!(mf >> T >> M >> N0 >> K) || K > 8) { fprintf(stderr, "bad demo_meta.txt\n"); return 2; }
  const int N = argc > 5 && atoi(argv[5]) > 0 ? atoi(argv[5]) : N0;
  if (N < K) { fprintf(stderr, "need at least %d neurons\n", K); return 2; }
  const std::vector<int16_t> X = load_bin<int16_t>(dir + "/demo_x.bin", (size_t)M * T);
  const std::vector<float> Yf = load_bin<float>(dir + "/demo_yf.bin", (size_t)2 * M * T);
  const std::vector<int32_t> src0 = load_bin<int32_t>(dir + "/demo_slots.bin", N0);
  const std::vector<uint8_t> bank0 = load_bin<uint8_t>(dir + "/demo_slots.bin", N0, (size_t)N0 * 4);
  float xs;                                           // raw input -> dF/F (the kernel's <16,6> input format)
  const std::vector<Model> ms = load_models(dir + "/demo_cpu_model.txt", xs);
  std::vector<int32_t> src(N);
  std::vector<uint8_t> bank(N);
  for (int s = 0; s < N; ++s) {                       // more slots than exported: repeat the non-showcase slots
    const int j = s < N0 ? s : K + (s - K) % (N0 - K);
    src[s] = src0[j]; bank[s] = bank0[j];
  }

#ifdef _WIN32
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);
  timeBeginPeriod(1);
  SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
  auto sock = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in to{}, me{};
  to.sin_family = AF_INET; to.sin_port = htons(port);
  if (inet_pton(AF_INET, host, &to.sin_addr) != 1) { fprintf(stderr, "bad address %s\n", host); return 2; }
  me.sin_family = AF_INET; me.sin_port = htons(port + 1); me.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(sock, (sockaddr *)&me, sizeof me) < 0) { fprintf(stderr, "cannot bind the command port %d\n", port + 1); return 2; }
#ifdef _WIN32
  u_long nb = 1;
  ioctlsocket(sock, FIONBIO, &nb);
#else
  fcntl(sock, F_SETFL, O_NONBLOCK);
#endif

  std::vector<float> h((size_t)N * 32, 0.0f), x(N), y(N), yb(N);
  std::vector<char> unchecked(N, 0);
  std::vector<double> v_in, v_run, v_out, v_e2e;
  uint64_t checked = 0, mism = 0;
  uint32_t late = 0, dropped = 0;
  float max_err = 0;
  const float tol = 1e-3f;                            // as gru_cpu.cpp's check against the float64 reference
  set_threads(threads);
  fprintf(stderr, "cpu demo: %d slots, %d sources x %d frames, %d of %d threads; sending to %s:%d, commands on %d\n", N, M, T,
          threads, hw, host, port, port + 1);

  FILE *log = fopen("demo_cpu_log.csv", "w");
  fprintf(log, "frame,pass,t,threads,in_us,run_us,out_us,e2e_us,map_us,late,mismatches_this_frame,max_err_this_frame\n");
  const auto period = std::chrono::nanoseconds(33333333);
  tp due = now() + period;
  long frame = 0;
  int t = 0, pass = 0;
  double map_us = 0;
  while (!stop_flag && (frames_max == 0 || frame < frames_max)) {
    sleep_until(due);                                 // paced 30 Hz: frame f is due at start + f * 33.3 ms
    const tp t0 = now();
    for (int s = 0; s < N; ++s) x[s] = X[(size_t)src[s] * T + t] * xs;
    const tp t1 = now();
    step(ms, bank.data(), h.data(), x.data(), y.data(), N);
    const tp t2 = now();
    memcpy(yb.data(), y.data(), (size_t)N * sizeof(float));
    const tp t3 = now();                              // every rate is in the output buffer
    const bool is_late = us(due, t3) > 33333.3;
    late += is_late;

    uint64_t m_frame = 0;                             // the check runs after the timed window, as on the board
    float e_frame = 0;
    for (int s = 0; s < N; ++s) {
      if (unchecked[s]) continue;
      ++checked;
      const float e = std::fabs(yb[s] - Yf[((size_t)bank[s] * M + src[s]) * T + t]);
      e_frame = std::max(e_frame, e);
      if (!(e <= tol)) ++m_frame;
    }
    mism += m_frame;
    max_err = std::max(max_err, e_frame);
    const double e2e = us(t0, t3);
    v_in.push_back(us(t0, t1)); v_run.push_back(us(t1, t2)); v_out.push_back(us(t2, t3)); v_e2e.push_back(e2e);
    fprintf(log, "%ld,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%llu,%.3g\n", frame, pass, t, threads, us(t0, t1), us(t1, t2), us(t2, t3),
            e2e, map_us, (int)is_late, (unsigned long long)m_frame, e_frame);

    Packet p{};
    p.magic = 0x53414743; p.frame = (uint32_t)frame; p.t = t; p.pass = pass;
    p.in_us = (float)us(t0, t1); p.run_us = (float)us(t1, t2); p.out_us = (float)us(t2, t3); p.e2e_us = (float)e2e;
    p.map_us = (float)map_us;
    p.checked = checked; p.mismatches = mism; p.n_slots = N; p.k = K;
    for (int i = 0; i < K; ++i) { p.bank[i] = bank[i]; p.y[i] = yb[i]; }
    p.threads = threads; p.late = late; p.dropped = dropped; p.max_err = max_err;
    sendto(sock, (const char *)&p, sizeof p, 0, (sockaddr *)&to, sizeof to);

    char cmd;
    while (recv(sock, &cmd, 1, 0) == 1) {             // commands from the plot window, between frames
      if (cmd == 'q') stop_flag = 1;
      if (cmd == 'b' && K >= 6) {
        const tp a = now();
        bank[4] ^= 1; bank[5] ^= 1;
        map_us = us(a, now());
        unchecked[4] = unchecked[5] = 1;
        fprintf(stderr, "frame %ld: slots 4, 5 -> bank %d\n", frame, bank[4]);
      }
      if (cmd == 't') {
        const int steps[] = {8, 4, 2, 1};
        int next = hw;
        for (int c : steps) if (c < threads) { next = c; break; }
        threads = next;
        set_threads(threads);
        fprintf(stderr, "frame %ld: %d threads\n", frame, threads);
      }
    }
    ++frame;
    if (++t == T) {                                   // end of the traces: reset every state and replay
      std::fill(h.begin(), h.end(), 0.0f);
      std::fill(unchecked.begin(), unchecked.end(), 0);
      t = 0; ++pass;
    }
    due += period;
    const tp n2 = now();
    if (n2 > due + period) {                          // more than a frame behind: skip the frames that cannot start
      const long skip = (long)((n2 - due) / period);
      dropped += (uint32_t)skip;
      due += period * skip;
    }
  }
  fclose(log);
  printf("frames,%ld,N,%d,threads,%d,in_p50,%.1f,run_p50,%.1f,out_p50,%.1f,e2e_p50,%.1f,e2e_p99,%.1f,late,%u,dropped,%u,"
         "checked,%llu,mismatches,%llu,max_err,%.3g\n",
         frame, N, threads, pct(v_in, .5), pct(v_run, .5), pct(v_out, .5), pct(v_e2e, .5), pct(v_e2e, .99), late, dropped,
         (unsigned long long)checked, (unsigned long long)mism, max_err);
#ifdef _WIN32
  timeEndPeriod(1);
  WSACleanup();
#endif
  return mism ? 1 : 0;
}
