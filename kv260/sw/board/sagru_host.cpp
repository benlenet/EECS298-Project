// Host program for the SA-GRU kernel on the KV260 (m_axi variant), without PYNQ:
//   control registers through /dev/mem at the s_axi_control base, data buffers in a u-dma-buf (physically
//   contiguous, mapped uncached with O_SYNC). Register map from the HLS driver header xsagru_top_hw.h.
//
// usage:
//   sagru_host verify <ctrl_base_hex> <golden_dir> <tag>
//       replays the golden stream through the FPGA kernel (as hls/tb/tb_top.cpp cfg 0: all neurons per call,
//       bank switches, per-neuron resets, shadow-bank decoy at frames 100/200/250) and compares every output.
//   sagru_host l01 <ctrl_base_hex> <golden_dir> <tag> <N> <reps>     L0/L1 switch costs (see l01())
//   sagru_host bench <ctrl_base_hex> <golden_dir> <tag> <frames> <paced 0|1> <N> [<N> ...]
//       bank 0 for every neuron, inputs tiled from the golden traces; per frame: write N inputs, start RUN_FRAME,
//       wait for done, read N outputs. Prints CSV: end-to-end and kernel-only latency percentiles, CPU time.
//       paced=1 starts frames on a 30 Hz grid (live acquisition); paced=0 runs back to back.
//       Also writes the per-frame latencies to frames_n<N>_p<paced>.csv in the working directory.
//   sagru_host stream <ctrl_base_hex> <golden_dir> <tag> <in.bin> <out.bin>
//       recorded test-split batches through the kernel (bank 0, zero state per batch); see stream() and
//       ref/board_test.py.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>
#include <unistd.h>
#include <vector>

enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3 };
static const uint32_t A_CTRL = 0x00, A_X = 0x10, A_Y = 0x1c, A_PAYLOAD = 0x28, A_NMAP = 0x34, A_CMD = 0x40, A_ARG = 0x48,
                      A_N = 0x50, A_H = 0x58, A_STATUS = 0x60;
static const size_t NMAX = 57344, PAYLOAD_WORDS = 4096;
// buffer layout inside the u-dma-buf
static const size_t OFF_X = 0, OFF_Y = 0x20000, OFF_P = 0x40000, OFF_M = 0x50000, BUF_NEED = 0x60000;

static volatile uint32_t *regs;
static uint8_t *buf;
static uint64_t buf_phys;

static void wr(uint32_t a, uint32_t v) { regs[a / 4] = v; }
static uint32_t rd(uint32_t a) { return regs[a / 4]; }
static void wr64(uint32_t a, uint64_t v) { wr(a, (uint32_t)v); wr(a + 4, (uint32_t)(v >> 32)); }

typedef std::vector<std::vector<long long>> mat;
static mat load(const std::string &f) {
  mat m;
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::vector<long long> r;
    long long v;
    while (ss >> v) r.push_back(v);
    if (!r.empty()) m.push_back(r);
  }
  return m;
}

static uint64_t read_phys() {
  std::ifstream f("/sys/class/u-dma-buf/udmabuf0/phys_addr");
  std::string s;
  f >> s;
  return strtoull(s.c_str(), nullptr, 16);
}

static void setup(const char *base_hex) {
  const uint64_t base = strtoull(base_hex, nullptr, 16);
  int fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (fd < 0) { perror("/dev/mem"); exit(2); }
  regs = (volatile uint32_t *)mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, base);
  if (regs == MAP_FAILED) { perror("mmap regs"); exit(2); }
  // Kernel v3 and later keep mode registers between programs (n_start 0x70, ens_mode 0x78). This program uses none
  // of them: clear them at start, so that a mode left behind by another program cannot change its results. On a
  // v2 bitstream these addresses are not decoded and the writes do nothing.
  regs[0x70 / 4] = 0;
  regs[0x78 / 4] = 0;
  // Kernel v4: stop a doorbell loop that another program may have left running (auto-restart off, wait for idle),
  // then clear clk_auto (0xa0), ro_mode (0xb8) and ddr_mode (0x148).
  regs[0] = 0;
  for (int i = 0; i < 1000000 && !(regs[0] & 0x4); ++i) {}
  regs[0xa0 / 4] = 0;
  regs[0xb8 / 4] = 0;
  regs[0x148 / 4] = 0;
  // sync_mode 2 + O_SYNC: uncached, write-combining (Normal non-cacheable) mapping. The default (mode 1) maps the
  // buffer as Device memory, where the unaligned/vector accesses of memcpy and vectorised loops raise SIGBUS.
  {
    int sfd = open("/sys/class/u-dma-buf/udmabuf0/sync_mode", O_WRONLY);
    if (sfd < 0 || write(sfd, "2", 1) != 1) { perror("u-dma-buf sync_mode"); exit(2); }
    close(sfd);
  }
  int bfd = open("/dev/udmabuf0", O_RDWR | O_SYNC);                     // O_SYNC: uncached mapping
  if (bfd < 0) { perror("/dev/udmabuf0"); exit(2); }
  buf = (uint8_t *)mmap(nullptr, BUF_NEED, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
  if (buf == MAP_FAILED) { perror("mmap udmabuf"); exit(2); }
  buf_phys = read_phys();
  if (!buf_phys) { fprintf(stderr, "u-dma-buf physical address unknown\n"); exit(2); }
  wr64(A_X, buf_phys + OFF_X); wr64(A_Y, buf_phys + OFF_Y); wr64(A_PAYLOAD, buf_phys + OFF_P); wr64(A_NMAP, buf_phys + OFF_M);
}

// start one command and wait for ap_done; returns the time from start to done in microseconds
static double run(int cmd, int arg, int n, int h_active = 0) {
  wr(A_CMD, cmd); wr(A_ARG, arg); wr(A_N, n); wr(A_H, h_active);
  asm volatile("dsb sy" ::: "memory");                                    // buffer writes reach DDR before the start
  const auto t0 = std::chrono::steady_clock::now();
  wr(A_CTRL, 1);                                                          // ap_start
  long spins = 0;
  while (!(rd(A_CTRL) & 0x2)) {                                           // ap_done (clear on read)
    if (++spins % 100000 == 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0) {
      fprintf(stderr, "timeout: kernel did not finish cmd %d (n %d) within 5 s; ap_ctrl 0x%x\n", cmd, n, rd(A_CTRL));
      exit(3);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  asm volatile("dsb sy" ::: "memory");                                    // outputs are read only after done
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static int16_t *X() { return (int16_t *)(buf + OFF_X); }
static uint16_t *Yv() { return (uint16_t *)(buf + OFF_Y); }
static int64_t *P() { return (int64_t *)(buf + OFF_P); }
static uint8_t *M() { return buf + OFF_M; }

static void load_bank(const mat &Pm, int src, int dst) {
  for (size_t i = 0; i < Pm[src].size(); ++i) P()[i] = Pm[src][i];
  run(LOAD_BANK, dst, 0);
}

static int verify(const std::string &d, const std::string &t) {
  mat Xg = load(d + "/" + t + "_x.txt"), Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
      R = load(d + "/" + t + "_reset.txt"), Pm = load(d + "/" + t + "_payload.txt");
  const int T = (int)Xg.size(), N = (int)Xg[0].size();
  // reset every neuron used, load banks 0/1, map, then the stream with the shadow-bank decoy scenario
  for (int i = 0; i < N; ++i) M()[i] = 0x80;
  run(RESET_STATE, 0, N);
  load_bank(Pm, 0, 0); load_bank(Pm, 1, 1);
  for (int i = 0; i < N; ++i) M()[i] = (uint8_t)B[0][i];
  run(SET_BANKMAP, 0, N);
  long long mism = 0, checked = 0;
  for (int f = 0; f < T; ++f) {
    if (f == 100) load_bank(Pm, 0, 3);
    if (f == 200) load_bank(Pm, 2, 2);
    if (f == 250) load_bank(Pm, 3, 3);
    bool any_r = false, any_s = false;
    for (int i = 0; i < N; ++i) { any_r |= R[f][i] != 0; any_s |= f > 0 && B[f][i] != B[f - 1][i]; }
    if (any_r) { for (int i = 0; i < N; ++i) M()[i] = R[f][i] ? 0x80 : 0; run(RESET_STATE, 0, N); }
    if (any_s) { for (int i = 0; i < N; ++i) M()[i] = (uint8_t)B[f][i]; run(SET_BANKMAP, 0, N); }
    for (int i = 0; i < N; ++i) X()[i] = (int16_t)Xg[f][i];
    run(RUN_FRAME, 0, N);
    for (int i = 0; i < N; ++i) {
      ++checked;
      if ((long long)Yv()[i] != Yg[f][i]) {
        if (mism < 5) fprintf(stderr, "frame %d neuron %d: y %u expected %lld\n", f, i, Yv()[i], Yg[f][i]);
        ++mism;
      }
    }
  }
  printf("verify: frames %d, neurons %d, outputs checked %lld, mismatches %lld, status register %u\n", T, N, checked, mism, rd(A_STATUS));
  printf("%s\n", mism == 0 ? "BOARD RESULT PASS" : "BOARD RESULT FAIL");
  return mism == 0 ? 0 : 1;
}

static double cpu_s() {
  rusage u;
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}

static int bench(const std::string &d, const std::string &t, int frames, int paced, const std::vector<int> &ns) {
  mat Xg = load(d + "/" + t + "_x.txt"), Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
      R = load(d + "/" + t + "_reset.txt"), Pm = load(d + "/" + t + "_payload.txt");
  const int T = (int)Xg.size(), G = (int)Xg[0].size();
  std::vector<int> clean(G, 1);                                           // neurons that stay on bank 0, never reset
  for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) if (B[f][i] || R[f][i]) clean[i] = 0;
  load_bank(Pm, 0, 0);
  printf("n,frames,paced,e2e_p50_us,e2e_p99_us,e2e_max_us,kernel_p50_us,kernel_p99_us,kernel_max_us,cpu_per_frame_us,checked,mismatches\n");
  for (int N : ns) {
    if ((size_t)N > NMAX) { fprintf(stderr, "N %d > NMAX\n", N); return 2; }
    for (int i = 0; i < N; ++i) M()[i] = 0x80;
    run(RESET_STATE, 0, N);
    for (int i = 0; i < N; ++i) M()[i] = 0;
    run(SET_BANKMAP, 0, N);
    std::vector<double> e2e, ker;
    std::vector<uint16_t> y(N);
    long long checked = 0, mism = 0;
    const auto period = std::chrono::nanoseconds(33333333);
    auto next = std::chrono::steady_clock::now();
    const double c0 = cpu_s();
    for (int f = 0; f < frames; ++f) {
      const int ft = f % T;
      if (ft == 0 && f > 0) { for (int i = 0; i < N; ++i) M()[i] = 0x80; run(RESET_STATE, 0, N); }   // traces wrap
      if (paced) { next += period; std::this_thread::sleep_until(next); }
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < N; ++i) X()[i] = (int16_t)Xg[ft][i % G];
      const double k = run(RUN_FRAME, 0, N);
      memcpy(y.data(), Yv(), N * sizeof(uint16_t));
      const auto t1 = std::chrono::steady_clock::now();
      e2e.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      ker.push_back(k);
      if (f < T) for (int i = 0; i < N; ++i) if (clean[i % G]) { ++checked; mism += y[i] != Yg[ft][i % G]; }
    }
    const double cpu = (cpu_s() - c0) / frames * 1e6;
    auto pct = [](std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))]; };
    printf("%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%lld,%lld\n", N, frames, paced, pct(e2e, 0.5), pct(e2e, 0.99),
           *std::max_element(e2e.begin(), e2e.end()), pct(ker, 0.5), pct(ker, 0.99), *std::max_element(ker.begin(), ker.end()), cpu, checked, mism);
    fflush(stdout);
    char fn[64];                                   // per-frame latencies for the histogram: frames_n<N>_p<paced>.csv
    snprintf(fn, sizeof fn, "frames_n%d_p%d.csv", N, paced);
    if (FILE *fh = fopen(fn, "w")) {
      fprintf(fh, "n,paced,frame,e2e_us,kernel_us\n");
      for (size_t f = 0; f < e2e.size(); ++f) fprintf(fh, "%d,%d,%zu,%.2f,%.2f\n", N, paced, f, e2e[f], ker[f]);
      fclose(fh);
    }
    if (mism) { fprintf(stderr, "output mismatch at N = %d\n", N); return 1; }
  }
  return 0;
}

// L0 / L1 switch costs measured on the board (reps repetitions each, microseconds, p50 / p99 / max):
//   reg_rw       one AXI-Lite write plus read-back of the `arg` register (what a global-bank switch costs the host)
//   bankmap_N    SET_BANKMAP for N neurons: host writes N map bytes into the buffer + kernel run (start to done)
//   reset_N      RESET_STATE for N neurons, same split
//   load_bank    LOAD_BANK of one 897-word bank: host copy of the payload + kernel run
static int l01(const std::string &d, const std::string &t, int N, int reps) {
  mat Pm = load(d + "/" + t + "_payload.txt");
  auto pct = [](std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))]; };
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
  printf("op,n,reps,host_p50_us,host_p99_us,kernel_p50_us,kernel_p99_us,kernel_max_us\n");
  std::vector<double> h, k;
  for (int r = 0; r < reps; ++r) {
    const auto a = now();
    wr(A_ARG, r & 3);
    volatile uint32_t v = rd(A_ARG);
    (void)v;
    h.push_back(us(a, now()));
  }
  printf("reg_rw,1,%d,%.2f,%.2f,,,\n", reps, pct(h, 0.5), pct(h, 0.99));
  for (const int op : {SET_BANKMAP, RESET_STATE}) {
    h.clear(); k.clear();
    for (int r = 0; r < reps; ++r) {
      const auto a = now();
      for (int i = 0; i < N; ++i) M()[i] = op == SET_BANKMAP ? (uint8_t)(r & 1) : 0x80;
      h.push_back(us(a, now()));
      k.push_back(run(op, 0, N));
    }
    printf("%s,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f\n", op == SET_BANKMAP ? "bankmap" : "reset", N, reps, pct(h, 0.5), pct(h, 0.99),
           pct(k, 0.5), pct(k, 0.99), *std::max_element(k.begin(), k.end()));
  }
  h.clear(); k.clear();
  for (int r = 0; r < reps; ++r) {
    const auto a = now();
    for (size_t i = 0; i < Pm[1].size(); ++i) P()[i] = Pm[1][i];
    h.push_back(us(a, now()));
    k.push_back(run(LOAD_BANK, 1, 0));
  }
  printf("load_bank,%zu,%d,%.2f,%.2f,%.2f,%.2f,%.2f\n", Pm[1].size(), reps, pct(h, 0.5), pct(h, 0.99), pct(k, 0.5), pct(k, 0.99),
         *std::max_element(k.begin(), k.end()));
  return 0;
}

// Recorded batches through the kernel (ref/board_test.py): bank 0 for every neuron, every batch from a zero state.
// in: int32 nbatch, then per batch int32 B, int32 T, int16 x[T][B] (frame-major); out: same layout, uint16 y[T][B].
static int stream(const std::string &d, const std::string &t, const std::string &in_f, const std::string &out_f) {
  mat Pm = load(d + "/" + t + "_payload.txt");
  load_bank(Pm, 0, 0);
  FILE *fi = fopen(in_f.c_str(), "rb"), *fo = fopen(out_f.c_str(), "wb");
  if (!fi || !fo) { fprintf(stderr, "cannot open %s or %s\n", in_f.c_str(), out_f.c_str()); return 2; }
  int32_t nb = 0;
  if (fread(&nb, 4, 1, fi) != 1) { fprintf(stderr, "empty input\n"); return 2; }
  fwrite(&nb, 4, 1, fo);
  std::vector<int16_t> x;
  std::vector<uint16_t> y;
  long long frames = 0, outputs = 0;
  double kern_us = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int b = 0; b < nb; ++b) {
    int32_t hdr[2];
    if (fread(hdr, 4, 2, fi) != 2) { fprintf(stderr, "truncated header, batch %d\n", b); return 2; }
    const int B = hdr[0], T = hdr[1];
    if (B <= 0 || (size_t)B > NMAX || T <= 0) { fprintf(stderr, "bad batch %d: B %d T %d\n", b, B, T); return 2; }
    x.resize((size_t)B * T);
    y.resize((size_t)B * T);
    if (fread(x.data(), 2, x.size(), fi) != x.size()) { fprintf(stderr, "truncated batch %d\n", b); return 2; }
    for (int i = 0; i < B; ++i) M()[i] = 0x80;
    run(RESET_STATE, 0, B);
    for (int i = 0; i < B; ++i) M()[i] = 0;
    run(SET_BANKMAP, 0, B);
    for (int f = 0; f < T; ++f) {
      memcpy(X(), &x[(size_t)f * B], (size_t)B * sizeof(int16_t));
      kern_us += run(RUN_FRAME, 0, B);
      memcpy(&y[(size_t)f * B], Yv(), (size_t)B * sizeof(uint16_t));
    }
    fwrite(hdr, 4, 2, fo);
    fwrite(y.data(), 2, y.size(), fo);
    frames += T;
    outputs += (long long)B * T;
  }
  fclose(fi);
  fclose(fo);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("stream: batches %d, frames %lld, outputs %lld, kernel time %.3f s, wall %.3f s, status register %u\n", nb, frames,
         outputs, kern_us / 1e6, wall, rd(A_STATUS));
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: see the header of sagru_host.cpp\n"); return 2; }
  if (std::string(argv[1]) == "stream" && argc >= 7) { setup(argv[2]); return stream(argv[3], argv[4], argv[5], argv[6]); }
  const std::string mode = argv[1];
  setup(argv[2]);
  if (mode == "verify") return verify(argv[3], argv[4]);
  if (mode == "l01" && argc >= 7) return l01(argv[3], argv[4], atoi(argv[5]), atoi(argv[6]));
  if (mode == "bench" && argc >= 8) {
    std::vector<int> ns;
    for (int i = 7; i < argc; ++i) ns.push_back(atoi(argv[i]));
    return bench(argv[3], argv[4], atoi(argv[5]), atoi(argv[6]), ns);
  }
  fprintf(stderr, "bad arguments\n");
  return 2;
}
