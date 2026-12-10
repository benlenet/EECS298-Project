// Live demo host for the SA-GRU kernel v3 (C = 8) on the KV260.
//
// Replays real held-out CASCADE recordings (export_demo.py) through all N neuron slots at a paced 30 Hz, checks
// every output of every frame against the bit-exact integer model, and sends one UDP packet per frame to the
// laptop (demo_plot.py): frame number, phase times and the outputs of the K showcase slots.
//
// The laptop can send one-byte commands on the same UDP port:
//   'b'  move showcase slots 4 and 5 (GCaMP8 cells) between bank 0 (generalist) and bank 1 (GCaMP8 bank). The
//        switch is one SET_BANKMAP call between frames; the kernel keeps every hidden state. Those two slots
//        are left out of the check until the next pass, because their expected output after a mid-stream
//        switch depends on the frame of the switch.
//   'q'  stop.
// After the last frame of the traces every state is reset and the replay starts again (a new pass).
//
// Register map, buffer layout, the mixed buffer mapping and the sleep-then-poll wait are those of sagru_host2.cpp
// (cfg=o1), so the timings are comparable with the paper's. Build and run on the board, v3 bitstream loaded:
//   g++ -O3 -std=c++17 -o sagru_demo sagru_demo.cpp
//   sudo taskset -c 3 chrt -f 50 ./sagru_demo 0xA0000000 <demo dir> <laptop ip> [port 5005] [frames 0=forever]
//        [mhz 250] [cyc 2]
// At exit it prints p50 / p99 of every phase and the check totals, and writes demo_log.csv (one row per frame).
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <netinet/in.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <vector>

enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3 };
static const uint32_t A_CTRL = 0x00, A_GIE = 0x04, A_X = 0x10, A_Y = 0x1c, A_PAYLOAD = 0x28, A_NMAP = 0x34, A_CMD = 0x40,
                      A_ARG = 0x48, A_N = 0x50, A_H = 0x58, A_NSTART = 0x70, A_ENS = 0x78;
static const size_t NMAX = 57344;
static const size_t OFF_X = 0x00000, OFF_Y = 0x20000, OFF_P = 0x40000, OFF_M = 0x50000, BUF_NEED = 0xA0000;

static volatile uint32_t *regs;
static uint8_t *buf, *buf_c;                 // write-combining and cacheable mappings of the u-dma-buf
static uint64_t buf_phys;
static size_t line = 64;
static volatile sig_atomic_t stop_flag = 0;

typedef std::chrono::steady_clock::time_point tp;
static inline tp now() { return std::chrono::steady_clock::now(); }
static inline double us(tp a, tp b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static void wr(uint32_t a, uint32_t v) { regs[a / 4] = v; }
static uint32_t rd(uint32_t a) { return regs[a / 4]; }
static void wr64(uint32_t a, uint64_t v) { wr(a, (uint32_t)v); wr(a + 4, (uint32_t)(v >> 32)); }

static inline void dc_invalidate(const void *p, size_t n) {        // drop cached lines so the next read comes from memory
#ifdef __aarch64__
  uintptr_t a = (uintptr_t)p & ~(line - 1), e = (uintptr_t)p + n;
  for (; a < e; a += line) asm volatile("dc civac, %0" ::"r"(a) : "memory");
  asm volatile("dsb sy" ::: "memory");
#else
  (void)p; (void)n;
#endif
}
static inline void barrier() {
#ifdef __aarch64__
  asm volatile("dsb sy" ::: "memory");
#endif
}

template <class T> static std::vector<T> load_bin(const std::string &f, size_t n) {
  std::vector<T> v(n);
  FILE *fh = fopen(f.c_str(), "rb");
  if (!fh || fread(v.data(), sizeof(T), n, fh) != n) { fprintf(stderr, "cannot read %zu values from %s\n", n, f.c_str()); exit(2); }
  fclose(fh);
  return v;
}

#ifdef DEMO_FAKE
// Test build without a board (g++ -DDEMO_FAKE): memory stands in for the registers and the buffer, and a stand-in
// kernel answers RUN_FRAME with the expected outputs of each slot's current bank. It tests the host program, the
// packets and the laptop plot, not the kernel.
static const uint16_t *fk_Y;
static const int32_t *fk_src;
static int fk_M, fk_T, fk_t = 0;
static uint8_t fk_bank[NMAX];
static void setup(const char *) {
  regs = (volatile uint32_t *)calloc(0x1000, 1);
  buf = buf_c = (uint8_t *)calloc(BUF_NEED, 1);
  buf_phys = 0x10000000;
}
static void fake_kernel(int cmd, int n) {
  const uint8_t *m = buf + OFF_M;
  if (cmd == SET_BANKMAP) for (int s = 0; s < n; ++s) fk_bank[s] = m[s] & 7;
  if (cmd == RESET_STATE) fk_t = 0;
  if (cmd == RUN_FRAME) {
    uint16_t *y = (uint16_t *)(buf_c + OFF_Y);
    for (int s = 0; s < n; ++s) y[s] = fk_Y[((size_t)fk_bank[s] * fk_M + fk_src[s]) * fk_T + fk_t];
    fk_t = (fk_t + 1) % fk_T;
  }
  regs[A_CTRL / 4] = 0x2;                                              // done
}
#else
static void setup(const char *base_hex) {
  int fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (fd < 0) { perror("/dev/mem"); exit(2); }
  regs = (volatile uint32_t *)mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, strtoull(base_hex, nullptr, 16));
  if (regs == MAP_FAILED) { perror("mmap regs"); exit(2); }
  int sfd = open("/sys/class/u-dma-buf/udmabuf0/sync_mode", O_WRONLY);
  if (sfd < 0 || write(sfd, "2", 1) != 1) { perror("u-dma-buf sync_mode"); exit(2); }
  close(sfd);
  int bfd = open("/dev/udmabuf0", O_RDWR | O_SYNC);                   // O_SYNC + sync_mode 2: write-combining
  int cfd = open("/dev/udmabuf0", O_RDWR);                            // cacheable
  if (bfd < 0 || cfd < 0) { perror("/dev/udmabuf0"); exit(2); }
  buf = (uint8_t *)mmap(nullptr, BUF_NEED, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
  buf_c = (uint8_t *)mmap(nullptr, BUF_NEED, PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0);
  if (buf == MAP_FAILED || buf_c == MAP_FAILED) { perror("mmap udmabuf"); exit(2); }
  std::ifstream f("/sys/class/u-dma-buf/udmabuf0/phys_addr");
  std::string s;
  f >> s;
  buf_phys = strtoull(s.c_str(), nullptr, 16);
  if (!buf_phys) { fprintf(stderr, "u-dma-buf physical address unknown\n"); exit(2); }
#ifdef __aarch64__
  uint64_t ctr;
  asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
  line = 4u << ((ctr >> 16) & 0xf);
#endif
  wr64(A_X, buf_phys + OFF_X); wr64(A_Y, buf_phys + OFF_Y); wr64(A_PAYLOAD, buf_phys + OFF_P); wr64(A_NMAP, buf_phys + OFF_M);
  wr(A_GIE, 0); wr(A_NSTART, 0); wr(A_ENS, 0);                        // no start offset, no ensemble mode
}
#endif

static void start(int cmd, int arg, int n) {
  wr(A_CMD, cmd); wr(A_ARG, arg); wr(A_N, n); wr(A_H, 0);
  barrier();
  wr(A_CTRL, 1);
#ifdef DEMO_FAKE
  fake_kernel(cmd, n);
#endif
}
static void wait_done(tp t0, double sleep_us) {
  if (sleep_us > 50) {
    timespec ts{0, (long)(sleep_us * 1000)};
    clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr);
  }
  long spins = 0;
  while (!(rd(A_CTRL) & 0x2))
    if (++spins % 100000 == 0 && us(t0, now()) > 5e6) { fprintf(stderr, "timeout: ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); }
  barrier();
}
static double run(int cmd, int arg, int n) {                           // setup commands: poll
  const tp t0 = now();
  start(cmd, arg, n);
  wait_done(t0, 0);
  return us(t0, now());
}
static void write_map(const std::vector<uint8_t> &m) {                 // 16-byte words for the 128-bit map port
  const size_t n = m.size(), pad = (16 - n % 16) % 16;
  memcpy(buf + OFF_M, m.data(), n);
  memset(buf + OFF_M + n, 0, pad);
}

static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

#pragma pack(push, 1)
struct Packet {                                                         // little-endian, read by demo_plot.py
  uint32_t magic, frame, t, pass;
  float in_us, run_us, out_us, e2e_us, map_us;
  uint64_t checked, mismatches;
  uint32_t n_slots, k;
  uint8_t bank[8];
  uint16_t y[8];
};
#pragma pack(pop)

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: see the header of sagru_demo.cpp\n"); return 2; }
  const std::string dir = argv[2];
  const int port = argc > 4 ? atoi(argv[4]) : 5005;
  const long frames_max = argc > 5 ? atol(argv[5]) : 0;
  const double mhz = argc > 6 ? atof(argv[6]) : 250, cyc = argc > 7 ? atof(argv[7]) : 2;
  signal(SIGINT, [](int) { stop_flag = 1; });

  int T, M, N, K;
  std::ifstream mf(dir + "/demo_meta.txt");
  if (!(mf >> T >> M >> N >> K) || N > (int)NMAX || K > 8) { fprintf(stderr, "bad demo_meta.txt\n"); return 2; }
  const std::vector<int16_t> X = load_bin<int16_t>(dir + "/demo_x.bin", (size_t)M * T);
  const std::vector<uint16_t> Y = load_bin<uint16_t>(dir + "/demo_y.bin", (size_t)2 * M * T);
  std::vector<int32_t> src = load_bin<int32_t>(dir + "/demo_slots.bin", N);
  std::vector<uint8_t> bank(N);
  {
    FILE *fh = fopen((dir + "/demo_slots.bin").c_str(), "rb");
    fseek(fh, (long)N * 4, SEEK_SET);
    if (fread(bank.data(), 1, N, fh) != (size_t)N) { fprintf(stderr, "short demo_slots.bin\n"); return 2; }
    fclose(fh);
  }
  std::vector<std::vector<long long>> payload;
  {
    std::ifstream pf(dir + "/demo_payload.txt");
    std::string l;
    while (std::getline(pf, l)) {
      std::istringstream ss(l);
      std::vector<long long> r;
      long long v;
      while (ss >> v) r.push_back(v);
      if (!r.empty()) payload.push_back(r);
    }
    if (payload.size() < 2) { fprintf(stderr, "demo_payload.txt needs two banks\n"); return 2; }
  }

  int sock = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in to{}, me{};
  to.sin_family = AF_INET; to.sin_port = htons(port);
  if (inet_pton(AF_INET, argv[3], &to.sin_addr) != 1) { fprintf(stderr, "bad laptop address %s\n", argv[3]); return 2; }
  me.sin_family = AF_INET; me.sin_port = htons(port + 1); me.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(sock, (sockaddr *)&me, sizeof me) < 0) { perror("bind (commands port)"); return 2; }
  fcntl(sock, F_SETFL, O_NONBLOCK);

  setup(argv[1]);
#ifdef DEMO_FAKE
  fk_Y = Y.data(); fk_src = src.data(); fk_M = M; fk_T = T;
#endif
  for (int b = 0; b < 2; ++b) {                                         // banks 0 and 1, then the per-neuron map
    for (size_t i = 0; i < payload[b].size(); ++i) ((int64_t *)(buf + OFF_P))[i] = payload[b][i];
    run(LOAD_BANK, b, 0);
  }
  write_map(bank);
  run(SET_BANKMAP, 0, N);
  std::vector<uint8_t> resetmap(N, 0x80);
  write_map(resetmap);
  run(RESET_STATE, 0, N);
  fprintf(stderr, "demo: %d slots, %d sources x %d frames, showcase %d; banks loaded; sending to %s:%d, commands on %d\n",
          N, M, T, K, argv[3], port, port + 1);

  const double kern_us = N * cyc / mhz, period_ns = 1e9 / 30.0;
  std::vector<uint16_t> yb(N);
  std::vector<char> unchecked(N, 0);
  std::vector<double> v_in, v_run, v_out, v_e2e;
  uint64_t checked = 0, mism = 0;
  FILE *log = fopen("demo_log.csv", "w");
  fprintf(log, "frame,pass,t,in_us,run_us,out_us,e2e_us,map_us,mismatches_this_frame\n");
  timespec next;
  clock_gettime(CLOCK_MONOTONIC, &next);
  long frame = 0;
  int t = 0, pass = 0;
  double map_us = 0;
  int16_t *xin = (int16_t *)(buf + OFF_X);
  const uint16_t *yout = (const uint16_t *)(buf_c + OFF_Y);
  while (!stop_flag && (frames_max == 0 || frame < frames_max)) {
    next.tv_nsec += (long)period_ns;                                    // paced 30 Hz: one frame every 33.3 ms
    while (next.tv_nsec >= 1000000000L) { next.tv_nsec -= 1000000000L; next.tv_sec++; }
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, nullptr);

    const tp t0 = now();                                                // frame ready: write inputs
    for (int s = 0; s < N; ++s) xin[s] = X[(size_t)src[s] * T + t];
    barrier();
    const tp t1 = now();
    start(RUN_FRAME, 0, N);
    wait_done(t1, kern_us - 40);
    const tp t2 = now();
    dc_invalidate(yout, (size_t)N * 2);
    memcpy(yb.data(), yout, (size_t)N * 2);
    const tp t3 = now();                                                // every rate is back in host memory

    uint64_t m_frame = 0;                                               // the check runs after the timed window
    for (int s = 0; s < N; ++s) {
      if (unchecked[s]) continue;
      ++checked;
      if (yb[s] != Y[((size_t)bank[s] * M + src[s]) * T + t]) ++m_frame;
    }
    mism += m_frame;
    const double e2e = us(t0, t3);
    v_in.push_back(us(t0, t1)); v_run.push_back(us(t1, t2)); v_out.push_back(us(t2, t3)); v_e2e.push_back(e2e);
    fprintf(log, "%ld,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%llu\n", frame, pass, t, us(t0, t1), us(t1, t2), us(t2, t3), e2e, map_us,
            (unsigned long long)m_frame);

    Packet p{};
    p.magic = 0x53414744; p.frame = (uint32_t)frame; p.t = t; p.pass = pass;
    p.in_us = us(t0, t1); p.run_us = us(t1, t2); p.out_us = us(t2, t3); p.e2e_us = e2e; p.map_us = map_us;
    p.checked = checked; p.mismatches = mism; p.n_slots = N; p.k = K;
    for (int i = 0; i < K; ++i) { p.bank[i] = bank[i]; p.y[i] = yb[i]; }
    sendto(sock, &p, sizeof p, 0, (sockaddr *)&to, sizeof to);

    char cmd;
    while (recv(sock, &cmd, 1, 0) == 1) {                               // commands from the laptop, between frames
      if (cmd == 'q') stop_flag = 1;
      if (cmd == 'b' && K >= 6) {
        bank[4] ^= 1; bank[5] ^= 1;
        unchecked[4] = unchecked[5] = 1;
        write_map(bank);
        map_us = run(SET_BANKMAP, 0, N);
        fprintf(stderr, "frame %ld: slots 4, 5 -> bank %d (SET_BANKMAP over %d slots: %.0f us)\n", frame, bank[4], N, map_us);
      }
    }
    ++frame;
    if (++t == T) {                                                     // end of the traces: reset every state, replay
      write_map(resetmap);
      run(RESET_STATE, 0, N);
      write_map(bank);                                                  // the bank map stays as the laptop left it
      std::fill(unchecked.begin(), unchecked.end(), 0);
      t = 0; ++pass;
    }
  }
  fclose(log);
  printf("frames,%ld,N,%d,in_p50,%.1f,run_p50,%.1f,out_p50,%.1f,e2e_p50,%.1f,e2e_p99,%.1f,checked,%llu,mismatches,%llu\n", frame, N,
         pct(v_in, .5), pct(v_run, .5), pct(v_out, .5), pct(v_e2e, .5), pct(v_e2e, .99), (unsigned long long)checked,
         (unsigned long long)mism);
  return mism ? 1 : 0;
}
