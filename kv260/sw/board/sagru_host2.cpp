// Host program 2 for the SA-GRU kernel on the KV260 (overnight run O0 / O1 / O2): per-phase profile and the optimized
// host data path. The original sagru_host.cpp stays the known-good verifier; this program checks every output too.
//
// usage:
//   sagru_host2 prof <ctrl_hex> <golden_dir> <tag> <N> <frames> <paced 0|1> <label> [opts]
//       single bank (bank 0), inputs tiled from the golden traces, every output of the first pass checked.
//   sagru_host2 ens <ctrl_hex> <golden_dir> <tag> <stream prefix> <rois> <frames> <paced 0|1> <label> [opts]
//       delay ensemble: every ROI on three slots (banks 1, 2, 3 = d 2 / 4 / 6 of <tag>_payload.txt), inputs tiled from
//       <prefix>_x.bin, host-side alignment and averaging; raw outputs checked against <prefix>_y.bin and the averaged
//       output against <prefix>_avg.bin (ref/export_ensemble_stream.py):
//           avg[t] = ((y_d2[t-4] + y_d4[t-2] + y_d6[t]) * 21845 + 32768) >> 16
//   sagru_host2 v3 <ctrl_hex> <golden_dir> <tag> <label> [opts]          (kernel v3 bitstreams; opts need v3=1 or v3=2)
//       functional check against the v3 golden vectors (ref/export_v3.py), mirroring hls/tb/tb_top.cpp: cfg 0 (eight
//       banks with shadow-slot prefetch), cfg 3 (start offset: the stream at the top of the address range, up to three
//       passes per frame) and, with v3=2, cfg 4 / 5 (ensemble forwarding and on-chip combine). With wait=irq every
//       command of the check completes through the interrupt.
//   sagru_host2 maptime <ctrl_hex> <N> <label> [opts]
//       time of SET_BANKMAP and RESET_STATE for N neurons (200 calls each, p50 / p99 in microseconds).
//   sagru_host2 stream <ctrl_hex> <golden_dir> <tag> <N> <frames> <label> [opts]
//   sagru_host2 streamens <ctrl_hex> <golden_dir> <tag> <stream prefix> <rois> <frames> <label> [opts]
//       (GPU run, G1; kernel v3) streaming, overlapped batch and frame-to-decision runs with one RUN_FRAME per chunk
//       through the start-offset register: sched=stream|overlap|batch, k=<chunks>, paced=0|1 (overlap, batch), ro=0|1.
//       See measure_stream().
//   sagru_host2 ddr <ctrl_hex> <golden_dir> <tag> <N> <frames> <label> [opts]
//       (GPU run, G3c; kernel v4 with SG_V4_DDR, opts need v4=3) streaming with the state in DDR, N beyond the
//       on-chip capacity; needs /dev/udmabuf1. See measure_ddr().
//   opts (comma separated, defaults first):
//       buf=wc|cache|mixed  data buffers: uncached write-combining (O_SYNC, the original); cacheable with explicit cache
//                       maintenance from user space (dc cvac on the input before the start, dc civac on the output
//                       after done); or mixed: input through the write-combining mapping, output through the
//                       cacheable one (each physical page is only ever accessed through one of the two mappings)
//       in=legacy|copy|direct   input write: the original per-element loop from the text traces; memcpy of a prepared
//                       int16 frame; or (ens) the producer writes each ROI value straight into its three slots (NEON st3)
//       out=copy|inplace  output read: memcpy to a private vector first, or process in place in the DMA buffer
//       wait=poll|hybrid|irq   completion: busy-poll ap_done; sleep until shortly before the expected finish, then poll
//                       (hyb=<us> margin, default 150); or block on the UIO interrupt (uio=/dev/uioN; kernel v3 only)
//       dbuf=0|1        double buffering: two input and two output buffers, the kernel's buffer addresses change per
//                       call; while the kernel runs frame t the host writes frame t+1 and processes frame t-1
//       avg=scalar|neon ensemble averaging
//       cfg=o1          the host configuration kept in overnight phase O1: buf=mixed, in=copy (prof) or direct (ens),
//                       wait=hybrid with a 40 us margin; later options override it.
//       cfg=o1lp        the power-first mode: cfg=o1 plus per-frame clock scaling (clklow=10,clklead=600; paced runs). Build with -O3 (the scalar averaging loop is then
//                       vectorized by the compiler and is faster than the hand-written NEON version).
//       v3=0|1|2        kernel v3 registers: 1 = n_start (0x70) present, eight bank slots; 2 = also ens_mode (0x78)
//       ens=0|1|2       (mode ens, v3=2) kernel ensemble mode: 1 = input forwarding (the host writes one value per
//                       ROI), 2 = forwarding + on-chip combine (the host also reads one averaged value per ROI)
//       uio=auto        (wait=irq) find the UIO device named sagru-irq
//       mhz=250, cyc=4  PL clock and kernel cycles per slot, for the hybrid wait's expected run time
//       clklow=<MHz>    per-frame clock scaling (not with dbuf): the PL clock is raised to mhz before each frame's start
//                       and lowered to clklow after its outputs are read (one write each to the overlay's fclk
//                       set_rate file); the time to raise it is part of the start phase and of the latency
//       checkall=1      check every frame, not only the first pass over the traces (the state is reset at each
//                       wrap, so every pass must reproduce the same outputs); for long soak runs
//       v4=0|1|2|3      kernel v4 registers present: 1 = doorbell streaming and the clock request (released, chunk_n,
//                       clk_auto, done); 2 = also the fused readout (ro_mode, ro_dec, ro_sum0..3); 3 = also the
//                       state-in-DDR mode (st_r, st_w, ddr_mode, late)
//       srv=1           (stream / streamens, v4>=1) doorbell mode: the kernel runs SG_SERVE with auto-restart and the
//                       host only writes the chunk's data and the released counter
//       rok=1           (stream, v4=2) fused readout in the kernel: no y output, the host reads the decision register
//       clkauto=1       (v4>=1) the kernel asks for the full clock only while it works (hardware clock switch)
//       id=<hex>        expected build ID (bitstreams built with SG_BUILD_ID): the program runs SG_NOP, reads the
//                       build_id register (0x80) and exits with code 4 if it differs
//       clklead=<us>    (paced, with clklow) raise the clock this long BEFORE the frame is due, as a periodic frame
//                       source allows; the raise then costs no latency. Raises that finish after the frame was due
//                       are counted and reported on stderr.
//   Every mode clears the kernel's mode registers (n_start, ens_mode) when it starts and again when it ends.
//   Prints one CSV row (header with hdr=1): phases are p50 / p99 over frames in microseconds.
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

enum { RUN_FRAME = 0, LOAD_BANK = 1, RESET_STATE = 2, SET_BANKMAP = 3, SG_NOP = 4, SERVE = 5, SERVE_RESET = 6, LOAD_READOUT = 7 };
static const uint32_t A_CTRL = 0x00, A_GIE = 0x04, A_IER = 0x08, A_ISR = 0x0c, A_X = 0x10, A_Y = 0x1c, A_PAYLOAD = 0x28, A_NMAP = 0x34,
                      A_CMD = 0x40, A_ARG = 0x48, A_N = 0x50, A_H = 0x58, A_STATUS = 0x60, A_NSTART = 0x70, A_ENS = 0x78, A_BUILD_ID = 0x80;
// kernel v4 (v4=1): doorbell streaming and clock request; (v4=2) also the fused readout. Offsets from the generated
// driver header (xsagru_top_hw.h) of the G3 build.
static const uint32_t A_RELEASED = 0x90, A_CHUNKN = 0x98, A_CLKAUTO = 0xa0, A_DONE = 0xa8, A_ROMODE = 0xb8, A_RODEC = 0xc0,
                      A_ROSUM = 0xd0, A_ROSUM_STEP = 0x18;
// kernel v4 with the state in DDR (v4=3): address registers of the record buffer (read and write side), mode, late count
static const uint32_t A_STR = 0x130, A_STW = 0x13c, A_DDR = 0x148, A_LATE = 0x150;
static const size_t NMAX = 57344;
// buffer layout inside the 1 MB u-dma-buf: two input and two output buffers for double buffering
static const size_t OFF_X[2] = {0x00000, 0x60000}, OFF_Y[2] = {0x20000, 0x80000}, OFF_P = 0x40000, OFF_M = 0x50000, BUF_NEED = 0xA0000;

static volatile uint32_t *regs;
static uint8_t *buf, *buf_c;                 // write-combining mapping (always) and cacheable mapping (buf=cache|mixed)
static uint64_t buf_phys;
static bool in_cached = false, out_cached = false;
static int uio_fd = -1;
static size_t line = 64;
static int g_v3 = 0;                         // 0: v2 bitstream; 1: n_start register; 2: n_start and ens_mode registers
static bool g_ens_reg = false;               // the ens_mode register exists (v3=2, or any build with a build ID)
static int g_v4 = 0;                         // 1: doorbell / clock registers; 2: also the readout registers

typedef std::chrono::steady_clock::time_point tp;
static inline tp now() { return std::chrono::steady_clock::now(); }
static inline double us(tp a, tp b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static void wr(uint32_t a, uint32_t v) { regs[a / 4] = v; }
static uint32_t rd(uint32_t a) { return regs[a / 4]; }
static void wr64(uint32_t a, uint64_t v) { wr(a, (uint32_t)v); wr(a + 4, (uint32_t)(v >> 32)); }

typedef std::vector<std::vector<long long>> mat;
static mat load(const std::string &f) {
  mat m;
  std::ifstream in(f);
  if (!in) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  std::string l;
  while (std::getline(in, l)) {
    std::istringstream ss(l);
    std::vector<long long> r;
    long long v;
    while (ss >> v) r.push_back(v);
    if (!r.empty()) m.push_back(r);
  }
  return m;
}
template <class T> static std::vector<T> load_bin(const std::string &f) {
  FILE *fh = fopen(f.c_str(), "rb");
  if (!fh) { fprintf(stderr, "cannot open %s\n", f.c_str()); exit(2); }
  fseek(fh, 0, SEEK_END);
  const long n = ftell(fh);
  fseek(fh, 0, SEEK_SET);
  std::vector<T> v(n / sizeof(T));
  if (fread(v.data(), sizeof(T), v.size(), fh) != v.size()) { fprintf(stderr, "short read %s\n", f.c_str()); exit(2); }
  fclose(fh);
  return v;
}

// ---- cache maintenance from EL0 (Linux sets SCTLR_EL1.UCI, so dc cvac / dc civac are allowed in user space)
static inline void dc_clean(const void *p, size_t n) {            // write dirty lines to memory, keep them cached
  uintptr_t a = (uintptr_t)p & ~(line - 1), e = (uintptr_t)p + n;
  for (; a < e; a += line) asm volatile("dc cvac, %0" :: "r"(a) : "memory");
  asm volatile("dsb sy" ::: "memory");
}
static inline void dc_invalidate(const void *p, size_t n) {       // drop (clean) lines so the next read comes from memory
  uintptr_t a = (uintptr_t)p & ~(line - 1), e = (uintptr_t)p + n;
  for (; a < e; a += line) asm volatile("dc civac, %0" :: "r"(a) : "memory");
  asm volatile("dsb sy" ::: "memory");
}

static void setup(const char *base_hex, const std::string &bufmode, const std::string &uio) {
  const uint64_t base = strtoull(base_hex, nullptr, 16);
  int fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (fd < 0) { perror("/dev/mem"); exit(2); }
  regs = (volatile uint32_t *)mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, base);
  if (regs == MAP_FAILED) { perror("mmap regs"); exit(2); }
  in_cached = bufmode == "cache";
  out_cached = bufmode == "cache" || bufmode == "mixed";
  {
    int sfd = open("/sys/class/u-dma-buf/udmabuf0/sync_mode", O_WRONLY);
    if (sfd < 0 || write(sfd, "2", 1) != 1) { perror("u-dma-buf sync_mode"); exit(2); }
    close(sfd);
  }
  int bfd = open("/dev/udmabuf0", O_RDWR | O_SYNC);                   // O_SYNC + sync_mode 2: write-combining mapping
  if (bfd < 0) { perror("/dev/udmabuf0"); exit(2); }
  buf = (uint8_t *)mmap(nullptr, BUF_NEED, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
  if (buf == MAP_FAILED) { perror("mmap udmabuf"); exit(2); }
  buf_c = buf;
  if (out_cached) {
    int cfd = open("/dev/udmabuf0", O_RDWR);                          // without O_SYNC the mapping is cacheable
    if (cfd < 0) { perror("/dev/udmabuf0 (cached)"); exit(2); }
    buf_c = (uint8_t *)mmap(nullptr, BUF_NEED, PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0);
    if (buf_c == MAP_FAILED) { perror("mmap udmabuf cached"); exit(2); }
  }
  std::ifstream f("/sys/class/u-dma-buf/udmabuf0/phys_addr");
  std::string s;
  f >> s;
  buf_phys = strtoull(s.c_str(), nullptr, 16);
  if (!buf_phys) { fprintf(stderr, "u-dma-buf physical address unknown\n"); exit(2); }
  uint64_t ctr;
  asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
  line = 4u << ((ctr >> 16) & 0xf);
  wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]); wr64(A_PAYLOAD, buf_phys + OFF_P); wr64(A_NMAP, buf_phys + OFF_M);
  if (!uio.empty()) {
    std::string dev = uio;
    if (uio == "auto") {                                               // the overlay's node: sagru-irq
      dev.clear();
      for (int i = 0; i < 16 && dev.empty(); ++i) {
        std::ifstream nf("/sys/class/uio/uio" + std::to_string(i) + "/name");
        std::string nm;
        if (nf >> nm && nm.find("sagru") != std::string::npos) dev = "/dev/uio" + std::to_string(i);
      }
      if (dev.empty()) { fprintf(stderr, "no UIO device named sagru-irq (modprobe uio_pdrv_genirq of_id=generic-uio?)\n"); exit(2); }
    }
    uio_fd = open(dev.c_str(), O_RDWR);
    if (uio_fd < 0) { perror(dev.c_str()); exit(2); }
    wr(A_GIE, 0); wr(A_IER, 1);                                        // ap_done interrupt source; GIE is set per call
  }
}
static inline void clear_isr() { const uint32_t v = rd(A_ISR); if (v) wr(A_ISR, v); }   // ISR bits toggle on write

struct Wait { int mode = 0; double margin_us = 150; };                  // 0 poll, 1 hybrid, 2 irq
static Wait g_wait;
static long g_polls = 0;

static inline void uio_enable() { uint32_t one = 1; if (write(uio_fd, &one, 4) != 4) { perror("uio enable"); exit(3); } }
static inline void start(int cmd, int arg, int n, int xi = 0, int yi = 0, bool set_addr = false, int n_start = 0, int ens = 0) {
  if (set_addr) { wr64(A_X, buf_phys + OFF_X[xi]); wr64(A_Y, buf_phys + OFF_Y[yi]); }
  wr(A_CMD, cmd); wr(A_ARG, arg); wr(A_N, n); wr(A_H, 0);
  if (g_v3 >= 1) wr(A_NSTART, n_start);
  if (g_v3 >= 2) wr(A_ENS, ens);
  if (uio_fd >= 0) {
    if (g_wait.mode == 2) { clear_isr(); wr(A_GIE, 1); uio_enable(); }  // no stale interrupt, then unmask the line
    else wr(A_GIE, 0);                                                  // polled calls raise no interrupt
  }
  asm volatile("dsb sy" ::: "memory");
  wr(A_CTRL, 1);
}
static inline void wait_done(tp t0, double expect_us) {
  if (g_wait.mode == 2) {
    for (;;) {
      uint32_t cnt;
      if (read(uio_fd, &cnt, 4) != 4) { perror("uio read"); exit(3); }  // blocks until the interrupt (the driver masks the line)
      clear_isr();
      if (rd(A_CTRL) & 0x2) break;                                      // ap_done (clear on read)
      uio_enable();                                                     // an event left from earlier: wait again
    }
    asm volatile("dsb sy" ::: "memory");
    return;
  }
  if (g_wait.mode == 1 && expect_us > g_wait.margin_us + 50) {
    timespec ts;
    const long ns = (long)((expect_us - g_wait.margin_us) * 1000);
    ts.tv_sec = 0; ts.tv_nsec = ns;
    clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr);
  }
  long spins = 0;
  while (!(rd(A_CTRL) & 0x2)) {
    if (++spins % 100000 == 0 && us(t0, now()) > 5e6) { fprintf(stderr, "timeout: ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); }
  }
  g_polls += spins;
  asm volatile("dsb sy" ::: "memory");
}
static double run(int cmd, int arg, int n) {                            // setup commands: always poll
  const Wait w = g_wait;
  g_wait.mode = 0;
  start(cmd, arg, n);
  const tp t0 = now();
  wait_done(t0, 0);
  g_wait = w;
  return us(t0, now());
}

static int16_t *X(int i = 0) { return (int16_t *)((in_cached ? buf_c : buf) + OFF_X[i]); }
static uint16_t *Y(int i = 0) { return (uint16_t *)((out_cached ? buf_c : buf) + OFF_Y[i]); }
static int64_t *P() { return (int64_t *)(buf + OFF_P); }               // payload and map: always write-combining
static uint8_t *M() { return buf + OFF_M; }
static void sync_small(void *, size_t) {}
static void load_bank(const mat &Pm, int src, int dst) {
  for (size_t i = 0; i < Pm[src].size(); ++i) P()[i] = Pm[src][i];
  sync_small(P(), Pm[src].size() * 8);
  run(LOAD_BANK, dst, 0);
}
static void set_map(int N, const std::vector<uint8_t> &m, int cmd) {
  memcpy(M(), m.data(), N);
  memset(M() + N, 0, (16 - N % 16) % 16);                               // the wide map port reads whole 16-byte words
  sync_small(M(), N);
  run(cmd, 0, N);
}

static double cpu_s() {
  rusage u;
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}
static double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}

struct Opts {
  std::string buf = "wc", in = "legacy", out = "copy", wait = "poll", avg = "scalar", uio = "";
  int dbuf = 0, hdr = 0, v3 = 0, ens = 0, checkall = 0, k = 64, ro = 0, paced = 1, v4 = 0, srv = 0, rok = 0, clkauto = 0;
  std::string sched = "stream";
  uint32_t id = 0;
  double hyb = 150, mhz = 250, cyc = 4, clklow = 0, clklead = 0;
};
static Opts parse(const char *s, bool ens) {
  Opts o;
  std::stringstream ss(s ? s : "");
  std::string kv;
  while (std::getline(ss, kv, ',')) {
    const size_t e = kv.find('=');
    if (e == std::string::npos) continue;
    const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
    if (k == "cfg" && (v == "o1" || v == "o1lp")) {                    // the kept O1 configuration; o1lp = power first
      o.buf = "mixed"; o.in = ens ? "direct" : "copy"; o.wait = "hybrid"; o.hyb = 40;
      if (v == "o1lp") { o.clklow = 10; o.clklead = 600; }
    }
    else if (k == "buf") o.buf = v; else if (k == "in") o.in = v; else if (k == "out") o.out = v; else if (k == "wait") o.wait = v;
    else if (k == "avg") o.avg = v; else if (k == "uio") o.uio = v; else if (k == "dbuf") o.dbuf = atoi(v.c_str());
    else if (k == "hdr") o.hdr = atoi(v.c_str()); else if (k == "hyb") o.hyb = atof(v.c_str());
    else if (k == "v3") o.v3 = atoi(v.c_str()); else if (k == "ens") o.ens = atoi(v.c_str());
    else if (k == "mhz") o.mhz = atof(v.c_str()); else if (k == "cyc") o.cyc = atof(v.c_str());
    else if (k == "clklow") o.clklow = atof(v.c_str()); else if (k == "clklead") o.clklead = atof(v.c_str());
    else if (k == "checkall") o.checkall = atoi(v.c_str());
    else if (k == "k") o.k = atoi(v.c_str()); else if (k == "ro") o.ro = atoi(v.c_str()); else if (k == "paced") o.paced = atoi(v.c_str());
    else if (k == "sched") o.sched = v; else if (k == "id") o.id = (uint32_t)strtoul(v.c_str(), nullptr, 16);
    else if (k == "v4") o.v4 = atoi(v.c_str()); else if (k == "srv") o.srv = atoi(v.c_str()); else if (k == "rok") o.rok = atoi(v.c_str());
    else if (k == "clkauto") o.clkauto = atoi(v.c_str());
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); exit(2); }
  }
  return o;
}

static inline void avg3_scalar(const uint16_t *y2, const uint16_t *y4, const uint16_t *y6, uint16_t *o, int n) {
  for (int i = 0; i < n; ++i) o[i] = (uint16_t)((((uint32_t)y2[i] + y4[i] + y6[i]) * 21845u + 32768u) >> 16);
}
static inline void avg3_neon(const uint16_t *y2, const uint16_t *y4, const uint16_t *y6, uint16_t *o, int n) {
  const uint32x4_t k = vdupq_n_u32(21845u), r = vdupq_n_u32(32768u);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const uint16x8_t a = vld1q_u16(y2 + i), b = vld1q_u16(y4 + i), c = vld1q_u16(y6 + i);
    uint32x4_t lo = vaddq_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(b)), vmovl_u16(vget_low_u16(c)));
    uint32x4_t hi = vaddq_u32(vaddl_u16(vget_high_u16(a), vget_high_u16(b)), vmovl_u16(vget_high_u16(c)));
    lo = vshrq_n_u32(vmlaq_u32(r, lo, k), 16);
    hi = vshrq_n_u32(vmlaq_u32(r, hi, k), 16);
    vst1q_u16(o + i, vcombine_u16(vmovn_u32(lo), vmovn_u32(hi)));
  }
  avg3_scalar(y2 + i, y4 + i, y6 + i, o + i, n - i);
}

// One measured run. ens = false: single bank, N slots. ens = true: R ROIs on 3 slots each.
static int measure(bool ens, const std::string &d, const std::string &t, const std::string &prefix, int NR, int frames, int paced,
                   const std::string &label, const Opts &o) {
  mat Pm = load(d + "/" + t + "_payload.txt");
  int T = 0, G = 0;
  std::vector<int16_t> xs;                    // source frames [T][G] int16
  std::vector<uint16_t> yg, ag;               // expected outputs: single [T][G]; ens raw [T][G][3] and averaged [T][G]
  std::vector<char> clean;
  mat Xg;
  if (!ens) {
    Xg = load(d + "/" + t + "_x.txt");
    mat Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"), R = load(d + "/" + t + "_reset.txt");
    T = (int)Xg.size(); G = (int)Xg[0].size();
    clean.assign(G, 1);
    for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) if (B[f][i] || R[f][i]) clean[i] = 0;
    xs.resize((size_t)T * G); yg.resize((size_t)T * G);
    for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) { xs[(size_t)f * G + i] = (int16_t)Xg[f][i]; yg[(size_t)f * G + i] = (uint16_t)Yg[f][i]; }
  } else {
    std::ifstream mf(prefix + "_meta.txt");
    mf >> T >> G;
    xs = load_bin<int16_t>(prefix + "_x.bin"); yg = load_bin<uint16_t>(prefix + "_y.bin"); ag = load_bin<uint16_t>(prefix + "_avg.bin");
    if ((int)xs.size() != T * G) { fprintf(stderr, "bad stream files\n"); return 2; }
  }
  const int R = NR, N = ens ? 3 * NR : NR;
  if ((size_t)N > NMAX) { fprintf(stderr, "N %d > NMAX\n", N); return 2; }
  // tiled source frames in the kernel's layout (what a frame source would hand over): [T][R] int16
  std::vector<int16_t> src((size_t)T * R);
  for (int f = 0; f < T; ++f) for (int i = 0; i < R; ++i) src[(size_t)f * R + i] = xs[(size_t)f * G + i % G];
  std::vector<int16_t> src3;                                            // ens, in=copy: frames already expanded to 3 slots
  if (ens && o.in == "copy") {
    src3.resize((size_t)T * N);
    for (int f = 0; f < T; ++f) for (int i = 0; i < N; ++i) src3[(size_t)f * N + i] = src[(size_t)f * R + i / 3];
  }
  // expected outputs per frame in the kernel's layout, so every frame is checked with a plain masked compare
  std::vector<uint16_t> ex((size_t)T * N), exa;
  std::vector<uint8_t> msk(N, 1);
  long long per_frame = 0;
  if (!ens) {
    for (int i = 0; i < N; ++i) { msk[i] = clean[i % G]; per_frame += msk[i]; }
    for (int f = 0; f < T; ++f) for (int i = 0; i < N; ++i) ex[(size_t)f * N + i] = yg[(size_t)f * G + i % G];
  } else {
    per_frame = N;
    exa.resize((size_t)T * R);
    for (int f = 0; f < T; ++f) for (int i = 0; i < R; ++i) {
      const size_t g = (size_t)f * G + i % G;
      ex[(size_t)f * N + 3 * i] = yg[g * 3]; ex[(size_t)f * N + 3 * i + 1] = yg[g * 3 + 1]; ex[(size_t)f * N + 3 * i + 2] = yg[g * 3 + 2];
      exa[(size_t)f * R + i] = ag[g];
    }
  }
  for (int b = 0; b < (int)Pm.size() && b < (g_v3 ? 8 : 4); ++b) load_bank(Pm, b, b);
  const int kens = ens ? o.ens : 0;                                     // kernel ensemble mode (v3=2 bitstreams)
  if (kens && g_v3 < 2) { fprintf(stderr, "ens=%d needs v3=2\n", kens); return 2; }
  if (kens && o.dbuf) { fprintf(stderr, "ens modes are not combined with dbuf here\n"); return 2; }
  std::vector<uint8_t> m(N + 16);
  auto reset_all = [&] {
    std::fill(m.begin(), m.end(), 0x80); set_map(N, m, RESET_STATE);
    for (int i = 0; i < N; ++i) m[i] = ens ? (uint8_t)(1 + i % 3) : 0;
    set_map(N, m, SET_BANKMAP);
  };
  reset_all();

  const bool inplace = o.out == "inplace";
  const size_t nbytes = (size_t)N * 2, nb_in = kens ? (size_t)R * 2 : nbytes, nb_out = kens == 2 ? (size_t)R * 2 : nbytes;
  std::vector<uint16_t> ypriv(N), avg(R), h2((size_t)5 * R), h4((size_t)3 * R), y6(R);
  std::vector<double> p_in, p_start, p_run, p_out, p_post, e2e, lat;
  long long checked = 0, mism = 0, achecked = 0, amism = 0;
  const double expect_us = N * o.cyc / o.mhz + 8;                       // cyc cycles per slot (4 at C = 4) at the PL clock
  const auto period = std::chrono::nanoseconds(33333333);

  auto write_input = [&](int f, int xi) {                               // frame f into input buffer xi
    const int ft = f % T;
    int16_t *x = X(xi);
    if (!ens) {
      if (o.in == "legacy") for (int i = 0; i < N; ++i) x[i] = (int16_t)Xg[ft][i % G];
      else memcpy(x, &src[(size_t)ft * R], nbytes);
    } else if (kens) {                                                  // kernel forwarding: one value per ROI
      memcpy(x, &src[(size_t)ft * R], nb_in);
    } else {
      const int16_t *s = &src[(size_t)ft * R];
      if (o.in == "legacy") for (int i = 0; i < R; ++i) { const int16_t v = (int16_t)xs[(size_t)ft * G + i % G]; x[3 * i] = v; x[3 * i + 1] = v; x[3 * i + 2] = v; }
      else if (o.in == "copy") memcpy(x, &src3[(size_t)ft * N], nbytes);
      else {                                                            // direct: each ROI value straight into its 3 slots
        int i = 0;
        for (; i + 8 <= R; i += 8) { const int16x8_t v = vld1q_s16(s + i); int16x8x3_t v3 = {{v, v, v}}; vst3q_s16(x + 3 * i, v3); }
        for (; i < R; ++i) { x[3 * i] = s[i]; x[3 * i + 1] = s[i]; x[3 * i + 2] = s[i]; }
      }
    }
    if (in_cached) dc_clean(x, nb_in);
  };
  // output of frame f from output buffer yi: read (+ align and average for the ensemble), then the untimed check
  auto read_output = [&](int f, int yi, double &t_out, double &t_post) {
    const int ft = f % T;
    const tp a = now();
    if (out_cached) dc_invalidate(Y(yi), nb_out);
    const uint16_t *y = Y(yi);
    if (!inplace) { memcpy(ypriv.data(), y, nb_out); y = ypriv.data(); }
    const tp b = now();
    bool have_avg = false;
    if (kens == 2) {                                                    // the kernel's combined output: nothing to do
      if ((f < T || o.checkall) && ft >= 4) {
        const uint16_t *ea = &exa[(size_t)ft * R];
        long long am = 0;
        for (int i = 0; i < R; ++i) am += y[i] != ea[i];
        amism += am; achecked += R;
      }
      t_out = us(a, b); t_post = 0;
      return;
    }
    if (ens) {
      uint16_t *c2 = &h2[(size_t)(f % 5) * R], *c4 = &h4[(size_t)(f % 3) * R];
      if (o.avg == "neon") {
        int i = 0;
        for (; i + 8 <= R; i += 8) { const uint16x8x3_t v = vld3q_u16(y + 3 * i); vst1q_u16(c2 + i, v.val[0]); vst1q_u16(c4 + i, v.val[1]); vst1q_u16(&y6[i], v.val[2]); }
        for (; i < R; ++i) { c2[i] = y[3 * i]; c4[i] = y[3 * i + 1]; y6[i] = y[3 * i + 2]; }
      } else {
        for (int i = 0; i < R; ++i) { c2[i] = y[3 * i]; c4[i] = y[3 * i + 1]; y6[i] = y[3 * i + 2]; }
      }
      if (ft >= 4) {                                                    // d2 from 4 frames back, d4 from 2 frames back
        const uint16_t *o2 = &h2[(size_t)((f + 1) % 5) * R], *o4 = &h4[(size_t)((f + 1) % 3) * R];
        if (o.avg == "neon") avg3_neon(o2, o4, y6.data(), avg.data(), R); else avg3_scalar(o2, o4, y6.data(), avg.data(), R);
        have_avg = true;
      }
    }
    const tp c = now();
    t_out = us(a, b); t_post = us(b, c);
    if (f < T || o.checkall) {                                          // check (untimed): raw outputs, then the average
      const uint16_t *e = &ex[(size_t)ft * N];
      const uint8_t *mk = msk.data();
      long long mm = 0;
      for (int i = 0; i < N; ++i) mm += (y[i] != e[i]) & mk[i];
      mism += mm; checked += per_frame;
      if (have_avg) {
        const uint16_t *ea = &exa[(size_t)ft * R];
        long long am = 0;
        for (int i = 0; i < R; ++i) am += avg[i] != ea[i];
        amism += am; achecked += R;
      }
    }
  };

  // per-frame clock scaling: one sysfs write per change (the fclk driver calls clk_set_rate)
  int clk_fd = -1;
  char hi_s[32], lo_s[32];
  const int hi_n = snprintf(hi_s, sizeof hi_s, "%.0f", o.mhz * 1e6), lo_n = snprintf(lo_s, sizeof lo_s, "%.0f", o.clklow * 1e6);
  if (o.clklow > 0) {
    clk_fd = open("/sys/devices/platform/axi/axi:clocking0/set_rate", O_WRONLY);
    if (clk_fd < 0) { perror("set_rate"); return 2; }
    if (pwrite(clk_fd, lo_s, lo_n, 0) != lo_n) { perror("set_rate write"); return 2; }
  }
  auto clk = [&](bool high) {
    if (clk_fd < 0) return;
    if (pwrite(clk_fd, high ? hi_s : lo_s, high ? hi_n : lo_n, 0) < 0) { perror("set_rate write"); exit(3); }
  };
  long late = 0;
  auto next = now();
  const double c0 = cpu_s();
  const tp w0 = now();
  if (!o.dbuf) {
    for (int f = 0; f < frames; ++f) {
      if (f % T == 0 && f > 0) reset_all();                             // traces wrap
      const bool lead = paced && clk_fd >= 0 && o.clklead > 0;
      if (paced) {
        next += period;
        if (lead) {                                                     // clock up ahead of the frame
          std::this_thread::sleep_until(next - std::chrono::nanoseconds((long long)(o.clklead * 1000)));
          clk(true);
          late += now() > next;
        }
        std::this_thread::sleep_until(next);
      }
      const tp t0 = now();
      write_input(f, 0);
      const tp t1 = now();
      if (!lead) clk(true);
      start(RUN_FRAME, 0, N, 0, 0, false, 0, kens);
      const tp t2 = now();
      wait_done(t2, expect_us);
      const tp t3 = now();
      double to, tpp;
      read_output(f, 0, to, tpp);
      clk(false);
      p_in.push_back(us(t0, t1)); p_start.push_back(us(t1, t2)); p_run.push_back(us(t2, t3)); p_out.push_back(to); p_post.push_back(tpp);
      e2e.push_back(us(t0, t3) + to); lat.push_back(us(t0, t3) + to + tpp);
    }
  } else {                                                              // double buffering (back to back, or paced)
    std::vector<tp> tin(frames);
    tin[0] = now();
    write_input(0, 0);
    p_in.push_back(us(tin[0], now()));
    for (int f = 0; f < frames; ++f) {
      if (f % T == 0 && f > 0) { fprintf(stderr, "dbuf: frames must be <= %d (no wrap)\n", T); return 2; }
      if (paced) { next += period; std::this_thread::sleep_until(next); }
      const tp t1 = now();
      start(RUN_FRAME, 0, N, f & 1, f & 1, true);
      const tp t2 = now();
      if (f + 1 < frames) { tin[f + 1] = now(); write_input(f + 1, (f + 1) & 1); p_in.push_back(us(tin[f + 1], now())); }
      if (f >= 1) {
        double to, tpp;
        read_output(f - 1, (f - 1) & 1, to, tpp);
        p_out.push_back(to); p_post.push_back(tpp);
        lat.push_back(us(tin[f - 1], now()));
      }
      wait_done(t2, 0);
      const tp t3 = now();
      p_start.push_back(us(t1, t2)); p_run.push_back(us(t2, t3));
    }
    double to, tpp;
    read_output(frames - 1, (frames - 1) & 1, to, tpp);
    p_out.push_back(to); p_post.push_back(tpp);
    lat.push_back(us(tin[frames - 1], now()));
    e2e = lat;
  }
  const double wall = us(w0, now()), cpu = (cpu_s() - c0) / frames * 1e6;
  if (clk_fd >= 0) { clk(true); close(clk_fd); }                        // leave the clock at the working rate
  if (o.clklead > 0) fprintf(stderr, "%s: clock raises that finished after the frame was due: %ld of %d\n", label.c_str(), late, frames);
  wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]);
  if (o.hdr)
    printf("label,mode,slots,rois,frames,paced,buf,in,out,wait,dbuf,avg,in_p50,in_p99,start_p50,run_p50,run_p99,out_p50,out_p99,post_p50,post_p99,"
           "e2e_p50,e2e_p99,e2e_max,lat_p50,lat_p99,period_us,cpu_per_frame_us,polls_per_frame,checked,mismatches,avg_checked,avg_mismatches\n");
  printf("%s,%s,%d,%d,%d,%d,%s,%s,%s,%s,%d,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.0f,%lld,%lld,%lld,%lld\n",
         label.c_str(), ens ? "ens" : "single", N, ens ? R : 0, frames, paced, o.buf.c_str(), o.in.c_str(), o.out.c_str(), o.wait.c_str(), o.dbuf,
         ens ? o.avg.c_str() : "", pct(p_in, 0.5), pct(p_in, 0.99), pct(p_start, 0.5), pct(p_run, 0.5), pct(p_run, 0.99), pct(p_out, 0.5), pct(p_out, 0.99),
         pct(p_post, 0.5), pct(p_post, 0.99), pct(e2e, 0.5), pct(e2e, 0.99), *std::max_element(e2e.begin(), e2e.end()), pct(lat, 0.5), pct(lat, 0.99),
         wall / frames, cpu, (double)g_polls / frames, checked, mism, achecked, amism);
  fflush(stdout);
  if (mism || amism) { fprintf(stderr, "OUTPUT MISMATCH (%lld raw, %lld averaged)\n", mism, amism); return 1; }
  return 0;
}

// ---- GPU run G1: streaming (M2), overlapped batch (M1) and frame to decision (M5) on kernel v3.
// Every call runs RUN_FRAME on a contiguous range of slots through the start-offset register; the kernel indexes x and
// y from 0 for the first slot of a call, so the two buffer addresses move with the range (ranges start at multiples
// of 8 values = one 128-bit bus word). The state of each neuron is read and written once per frame, as in a
// whole-frame call, so the outputs must equal the golden outputs bit for bit: every frame of the first pass (all
// frames with checkall=1) is checked after its timed part.
//   sched=stream   chunk j of the frame is released at t_frame + j * 33.333 ms / K_eff (chunk = 8 * ceil(U / 8K) units);
//                  the host writes it, runs it and reads its outputs; chunks released while the kernel was busy are
//                  merged into one call. Latency: release of the last chunk -> its outputs (ensemble: its averages;
//                  ro=1: the four decisions) in host memory.
//   sched=overlap  the whole frame is ready at t0; the host writes chunk j+1 and reads chunk j-1 while the kernel
//                  runs chunk j. Latency: t0 -> all outputs in host memory. paced=0|1.
//   sched=batch    one call per frame (the reference for overlap).
//   ro=1           host-side readout (single bank): 4 sums of int8 weights (<golden_dir>/readout_w.bin, N x 4) times the
//                  16-bit outputs, threshold 0.
static int measure_stream(bool ens, const std::string &d, const std::string &t, const std::string &prefix, int NR, int frames,
                          const std::string &label, const Opts &o) {
  if (g_v3 < 1) { fprintf(stderr, "stream / overlap need the start-offset register (v3=1)\n"); return 2; }
  mat Pm = load(d + "/" + t + "_payload.txt");
  int T = 0, G = 0;
  std::vector<int16_t> xs;
  std::vector<uint16_t> yg, ag;
  std::vector<char> clean;
  if (!ens) {
    mat Xg = load(d + "/" + t + "_x.txt"), Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"), Rs = load(d + "/" + t + "_reset.txt");
    T = (int)Xg.size(); G = (int)Xg[0].size();
    clean.assign(G, 1);
    for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) if (B[f][i] || Rs[f][i]) clean[i] = 0;
    xs.resize((size_t)T * G); yg.resize((size_t)T * G);
    for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) { xs[(size_t)f * G + i] = (int16_t)Xg[f][i]; yg[(size_t)f * G + i] = (uint16_t)Yg[f][i]; }
  } else {
    std::ifstream mf(prefix + "_meta.txt");
    mf >> T >> G;
    xs = load_bin<int16_t>(prefix + "_x.bin"); yg = load_bin<uint16_t>(prefix + "_y.bin"); ag = load_bin<uint16_t>(prefix + "_avg.bin");
    if ((int)xs.size() != T * G) { fprintf(stderr, "bad stream files\n"); return 2; }
  }
  const int R = NR, N = ens ? 3 * NR : NR;
  if ((size_t)N > NMAX) { fprintf(stderr, "N %d > NMAX\n", N); return 2; }
  const int kens = ens ? o.ens : 0;
  if (kens && g_v3 < 2) { fprintf(stderr, "ens=%d needs v3=2\n", kens); return 2; }
  std::vector<int16_t> src((size_t)T * R);
  for (int f = 0; f < T; ++f) for (int i = 0; i < R; ++i) src[(size_t)f * R + i] = xs[(size_t)f * G + i % G];
  std::vector<uint16_t> ex((size_t)T * N), exa;
  std::vector<uint8_t> msk(N, 1);
  long long per_frame = 0;
  if (!ens) {
    for (int i = 0; i < N; ++i) { msk[i] = clean[i % G]; per_frame += msk[i]; }
    for (int f = 0; f < T; ++f) for (int i = 0; i < N; ++i) ex[(size_t)f * N + i] = yg[(size_t)f * G + i % G];
  } else {
    per_frame = N;
    exa.resize((size_t)T * R);
    for (int f = 0; f < T; ++f) for (int i = 0; i < R; ++i) {
      const size_t g = (size_t)f * G + i % G;
      ex[(size_t)f * N + 3 * i] = yg[g * 3]; ex[(size_t)f * N + 3 * i + 1] = yg[g * 3 + 1]; ex[(size_t)f * N + 3 * i + 2] = yg[g * 3 + 2];
      exa[(size_t)f * R + i] = ag[g];
    }
  }
  std::vector<int8_t> W;
  if (o.ro || o.rok) {
    if (ens) { fprintf(stderr, "ro=1 / rok=1 are for the single-bank layout\n"); return 2; }
    if (o.rok && g_v4 < 2) { fprintf(stderr, "rok=1 needs v4=2\n"); return 2; }
    W = load_bin<int8_t>(d + "/readout_w.bin");
    if (W.size() < (size_t)N * 4) { fprintf(stderr, "readout_w.bin too short\n"); return 2; }
    W.resize((size_t)N * 4);
    // Neurons whose golden trace is not valid for a bank-0 run (bank switches, resets) get zero weights, so the
    // expected sums can be computed from the golden outputs alone.
    for (int i = 0; i < N; ++i) if (!msk[i]) { W[4 * (size_t)i] = W[4 * (size_t)i + 1] = W[4 * (size_t)i + 2] = W[4 * (size_t)i + 3] = 0; }
  }
  if (o.srv && (g_v4 < 1 || kens)) { fprintf(stderr, "srv=1 needs v4>=1 and the host-side ensemble layout\n"); return 2; }
  for (int b = 0; b < (int)Pm.size() && b < 8; ++b) load_bank(Pm, b, b);
  std::vector<uint8_t> m(N + 16);
  const uint32_t x_lo = (uint32_t)(buf_phys + OFF_X[0]), y_lo = (uint32_t)(buf_phys + OFF_Y[0]);
  if (((buf_phys + BUF_NEED) >> 32) != (buf_phys >> 32)) { fprintf(stderr, "DMA buffer crosses a 4 GB boundary\n"); return 2; }
  auto lean_regs = [&] {                                                // the registers that stay fixed during a run
    wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]);
    wr(A_CMD, RUN_FRAME); wr(A_ARG, 0); wr(A_H, 0);
    if (g_v3 >= 2) wr(A_ENS, kens);
  };
  auto reset_all = [&] {
    std::fill(m.begin(), m.end(), 0x80); set_map(N, m, RESET_STATE);
    for (int i = 0; i < N; ++i) m[i] = ens ? (uint8_t)(1 + i % 3) : 0;
    set_map(N, m, SET_BANKMAP);
    lean_regs();
  };
  reset_all();
  if (o.rok) {                                                          // fused readout: the weights go into the kernel
    for (int a = 0; a < N; a += 8192) {
      const int cnt = std::min(8192, N - a);
      for (int i = 0; i < cnt; ++i) { uint32_t v; memcpy(&v, &W[(size_t)(a + i) * 4], 4); P()[i] = (int64_t)(uint64_t)v; }
      start(LOAD_READOUT, 0, cnt, 0, 0, false, a, 0);
      wait_done(now(), 0);
    }
    lean_regs();
  }
  if (g_v4 >= 1) wr(A_CLKAUTO, o.clkauto);

  // chunks, in units (neurons, or ROIs of the ensemble)
  const int U = R;
  const bool batch = o.sched == "batch", stream = o.sched == "stream";
  const int c = batch ? ((U + 7) / 8) * 8 : 8 * ((U + 8 * o.k - 1) / (8 * o.k));
  const int ke = (U + c - 1) / c;
  auto xo = [&](int a) { return (ens && !kens) ? 3 * a : a; };          // element offsets of unit a in x and y
  auto yo = [&](int a) { return ens ? (kens == 2 ? a : 3 * a) : a; };
  const int ytot = yo(U);
  std::vector<uint16_t> ypriv(N + 16), avg(R), h2((size_t)5 * R), h4((size_t)3 * R), y6(R);
  std::vector<double> lat;
  long long checked = 0, mism = 0, achecked = 0, amism = 0, rchecked = 0, rmism = 0, merged = 0, calls = 0;
  double work = 0;
  long long acc[4];
  bool have_avg = false;

  auto write_chunk = [&](int ft, int a, int n) {
    int16_t *x = X(0);
    const int16_t *s = &src[(size_t)ft * R + a];
    if (!ens || kens) memcpy(x + a, s, (size_t)n * 2);
    else {
      int16_t *q = x + 3 * a;
      int i = 0;
      for (; i + 8 <= n; i += 8) { const int16x8_t v = vld1q_s16(s + i); int16x8x3_t v3 = {{v, v, v}}; vst3q_s16(q + 3 * i, v3); }
      for (; i < n; ++i) { q[3 * i] = s[i]; q[3 * i + 1] = s[i]; q[3 * i + 2] = s[i]; }
    }
    if (in_cached) dc_clean(x + xo(a), (size_t)(xo(a + n) - xo(a)) * 2);
  };
  auto start_chunk = [&](int a, int n) {
    wr(A_X, x_lo + 2 * (uint32_t)xo(a)); wr(A_Y, y_lo + 2 * (uint32_t)yo(a));
    wr(A_N, ens ? 3 * n : n); wr(A_NSTART, ens ? 3 * a : a);
    if (o.rok) wr(A_ROMODE, (a == 0 ? 3 : 1) | 4);                      // clear at the first chunk; no y output
    asm volatile("dsb sy" ::: "memory");
    wr(A_CTRL, 1);
    ++calls;
  };
  auto wait_chunk = [&](tp t_start, int n) {                            // n units; sleeps only when the kernel needs long
    const double expect = (ens ? 3 * n : n) * o.cyc / o.mhz + 2, remain = expect - us(t_start, now()) - g_wait.margin_us;
    if (g_wait.mode == 1 && remain > 50) {
      timespec ts;
      ts.tv_sec = 0; ts.tv_nsec = (long)(remain * 1000);
      clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr);
    }
    long spins = 0;
    while (!(rd(A_CTRL) & 0x2)) {
      if (++spins % 100000 == 0 && us(t_start, now()) > 5e6) { fprintf(stderr, "timeout: ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); }
    }
    g_polls += spins;
    asm volatile("dsb sy" ::: "memory");
  };
  auto read_chunk = [&](int f, int a, int n) {
    if (o.rok) return;                                                  // nothing was written to y
    const int ft = f % T, y0 = yo(a), yn = yo(a + n) - y0;
    const uint16_t *y = Y(0) + y0;
    if (out_cached) dc_invalidate(y, (size_t)yn * 2);
    memcpy(&ypriv[y0], y, (size_t)yn * 2);
    if (ens && kens != 2) {                                             // align and average this range of ROIs
      uint16_t *c2 = &h2[(size_t)(f % 5) * R + a], *c4 = &h4[(size_t)(f % 3) * R + a];
      const uint16_t *q = &ypriv[y0];
      for (int i = 0; i < n; ++i) { c2[i] = q[3 * i]; c4[i] = q[3 * i + 1]; y6[a + i] = q[3 * i + 2]; }
      if (ft >= 4) {
        avg3_scalar(&h2[(size_t)((f + 1) % 5) * R + a], &h4[(size_t)((f + 1) % 3) * R + a], &y6[a], &avg[a], n);
        have_avg = true;
      }
    }
    if (o.ro) {
      const int8_t *w = &W[(size_t)y0 * 4];
      const uint16_t *q = &ypriv[y0];
      long long s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int i = 0; i < yn; ++i) { const int v = q[i]; s0 += w[4 * i] * v; s1 += w[4 * i + 1] * v; s2 += w[4 * i + 2] * v; s3 += w[4 * i + 3] * v; }
      acc[0] += s0; acc[1] += s1; acc[2] += s2; acc[3] += s3;
    }
  };
  auto chunk_n = [&](int j) { return std::min(U, (j + 1) * c) - j * c; };

  // ---- doorbell mode (kernel v4): SG_SERVE with auto-restart; the host writes data and the released counter
  uint32_t released = 0x7ffffff0u, ro_frames = 0;
  auto serve_start = [&] {
    wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]);
    wr(A_N, N); wr(A_NSTART, 0); wr(A_ARG, ke); wr(A_H, 0); wr(A_CHUNKN, ens ? 3 * c : c); wr(A_RELEASED, released);
    if (g_v4 >= 2) wr(A_ROMODE, o.rok ? 5 : 0);
    wr(A_CMD, SERVE_RESET);
    asm volatile("dsb sy" ::: "memory");
    wr(A_CTRL, 1);
    { const tp t0 = now(); while (!(rd(A_CTRL) & 0x2)) { if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: serve reset, ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); } } }
    wr(A_CMD, SERVE);
    asm volatile("dsb sy" ::: "memory");
    wr(A_CTRL, 0x81);                                                   // ap_start + auto_restart
  };
  auto serve_stop = [&] {
    wr(A_CTRL, 0);                                                      // no further restarts
    const tp t0 = now();
    while (!(rd(A_CTRL) & 0x4)) { if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: kernel not idle, ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); } }
    (void)rd(A_CTRL);
  };
  auto ro_fetch = [&]() -> int {                                        // decision register of the frame that just ended
    uint32_t dv = rd(A_RODEC);
    const tp t0 = now();
    while ((dv >> 8) == ro_frames) { dv = rd(A_RODEC); if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: readout register\n"); exit(3); } }
    ro_frames = dv >> 8;
    return (int)(dv & 0xf);
  };
  if (o.rok) ro_frames = rd(A_RODEC) >> 8;
  if (o.srv) serve_start();

  const auto period = std::chrono::nanoseconds(33333333);
  const double dt_ns = 33333333.0 / ke;
  auto rel_time = [&](tp t_frame, int j) { return t_frame + std::chrono::nanoseconds((long long)(j * dt_ns)); };
  volatile int decisions = 0;
  tp next = now() + std::chrono::milliseconds(20);
  const double c0 = cpu_s();
  const tp w0 = now();
  for (int f = 0; f < frames; ++f) {
    const int ft = f % T;
    if (ft == 0 && f > 0) {                                             // traces wrap: reset, and skip one frame slot
      if (o.srv) serve_stop();
      reset_all();
      if (g_v4 >= 1) wr(A_CLKAUTO, o.clkauto);
      if (o.srv) serve_start();
      next = std::max(next, now()) + period;
    }
    acc[0] = acc[1] = acc[2] = acc[3] = 0;
    have_avg = false;
    if (o.srv) {
      int done = 0, readn = 0;                                          // chunks released; chunks whose outputs were read
      const uint32_t base = released;
      auto drain = [&](bool all) {                                      // read what the kernel has finished
        const tp td = now();
        for (long spins = 0;; ++spins) {
          const int fin = (int)(rd(A_DONE) - base);
          while (readn < fin) { read_chunk(f, readn * c, chunk_n(readn)); ++readn; }
          if (!all || readn >= done) break;
          if (spins % 4096 == 4095 && us(td, now()) > 5e6) {
            fprintf(stderr, "timeout: doorbell, released %u done %u ap_ctrl 0x%x\n", released, rd(A_DONE), rd(A_CTRL));
            wr(A_CTRL, 0); exit(3);
          }
        }
      };
      tp t_ref;
      if (stream) {
        const tp t_frame = next;
        while (done < ke) {
          const tp rt = rel_time(t_frame, done);
          const double gap = us(now(), rt);
          if (gap > 150) std::this_thread::sleep_until(rt - std::chrono::microseconds(60));
          else if (gap > 45) { timespec ts; ts.tv_sec = 0; ts.tv_nsec = 5000; clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr); }
          while (now() < rt) {}
          const tp a0 = now();
          const int rel = std::min(ke, (int)(std::chrono::duration<double, std::nano>(a0 - t_frame).count() / dt_ns) + 1);
          merged += rel - done - 1;
          const int a = done * c, n = std::min(U, rel * c) - a;
          write_chunk(ft, a, n);
          asm volatile("dsb sy" ::: "memory");
          released += (uint32_t)(rel - done);
          wr(A_RELEASED, released);                                     // the doorbell: the only control access per release
          ++calls;
          done = rel;
          drain(done == ke);
          work += us(a0, now());
        }
        t_ref = rel_time(t_frame, ke - 1);
        next = t_frame + period;
      } else {
        if (o.paced) { std::this_thread::sleep_until(next); next += period; }
        t_ref = now();
        for (int j = 0; j < ke; ++j) {
          write_chunk(ft, j * c, chunk_n(j));
          asm volatile("dsb sy" ::: "memory");
          wr(A_RELEASED, ++released);
          ++calls;
          done = j + 1;
          drain(done == ke);
        }
      }
      if (o.rok) decisions = ro_fetch();
      else if (o.ro) decisions = (acc[0] > 0) | ((acc[1] > 0) << 1) | ((acc[2] > 0) << 2) | ((acc[3] > 0) << 3);
      const double l = us(t_ref, now());
      lat.push_back(l);
      if (!stream) work += l;
    } else if (stream) {
      const tp t_frame = next;
      int done = 0;
      while (done < ke) {
        const tp rt = rel_time(t_frame, done);
        // Waiting for the release: sleep when the gap allows it. At K = 512 the gap (65 us) is shorter than a
        // sleep-and-wake on this board, so the host has to spin; a thread that spins all the time at real-time
        // priority is throttled by Linux for 50 ms in every second (seen as 44 ms latencies), so each such gap
        // starts with one minimal sleep (5 us requested), which keeps the thread below the throttling limit.
        const double gap = us(now(), rt);
        if (gap > 150) std::this_thread::sleep_until(rt - std::chrono::microseconds(60));
        else if (gap > 45) { timespec ts; ts.tv_sec = 0; ts.tv_nsec = 5000; clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr); }
        while (now() < rt) {}
        const tp a0 = now();
        const int rel = std::min(ke, (int)(std::chrono::duration<double, std::nano>(a0 - t_frame).count() / dt_ns) + 1);
        merged += rel - done - 1;
        const int a = done * c, n = std::min(U, rel * c) - a;
        write_chunk(ft, a, n);
        const tp ts = now();
        start_chunk(a, n);
        wait_chunk(ts, n);
        read_chunk(f, a, n);
        done = rel;
        work += us(a0, now());
      }
      if (o.rok) decisions = ro_fetch();
      else if (o.ro) decisions = (acc[0] > 0) | ((acc[1] > 0) << 1) | ((acc[2] > 0) << 2) | ((acc[3] > 0) << 3);
      lat.push_back(us(rel_time(t_frame, ke - 1), now()));
      next = t_frame + period;
    } else {
      if (o.paced) { std::this_thread::sleep_until(next); next += period; }
      const tp t0 = now();
      write_chunk(ft, 0, chunk_n(0));
      tp ts = now();
      start_chunk(0, chunk_n(0));
      for (int j = 1; j < ke; ++j) {
        write_chunk(ft, j * c, chunk_n(j));
        if (j >= 2) read_chunk(f, (j - 2) * c, chunk_n(j - 2));
        wait_chunk(ts, chunk_n(j - 1));
        ts = now();
        start_chunk(j * c, chunk_n(j));
      }
      if (ke >= 2) read_chunk(f, (ke - 2) * c, chunk_n(ke - 2));
      wait_chunk(ts, chunk_n(ke - 1));
      read_chunk(f, (ke - 1) * c, chunk_n(ke - 1));
      if (o.rok) decisions = ro_fetch();
      else if (o.ro) decisions = (acc[0] > 0) | ((acc[1] > 0) << 1) | ((acc[2] > 0) << 2) | ((acc[3] > 0) << 3);
      const double l = us(t0, now());
      lat.push_back(l);
      work += l;
    }
    // ---- untimed checks
    if (o.rok) {                                                        // the kernel's sums (64-bit registers) for the check
      for (int r = 0; r < 4; ++r) acc[r] = (long long)((uint64_t)rd(A_ROSUM + A_ROSUM_STEP * r) | ((uint64_t)rd(A_ROSUM + A_ROSUM_STEP * r + 4) << 32));
    }
    if (f < T || o.checkall) {
      if (o.rok) {
      } else if (kens == 2) {
        if (ft >= 4) {
          const uint16_t *ea = &exa[(size_t)ft * R];
          long long am = 0;
          for (int i = 0; i < R; ++i) am += ypriv[i] != ea[i];
          amism += am; achecked += R;
        }
      } else {
        const uint16_t *e = &ex[(size_t)ft * N];
        long long mm = 0;
        for (int i = 0; i < N; ++i) mm += (ypriv[i] != e[i]) & msk[i];
        mism += mm; checked += per_frame;
        if (have_avg) {
          const uint16_t *ea = &exa[(size_t)ft * R];
          long long am = 0;
          for (int i = 0; i < R; ++i) am += avg[i] != ea[i];
          amism += am; achecked += R;
        }
      }
      if (o.ro || o.rok) {                                              // the readout, from the golden outputs
        long long ref[4] = {0, 0, 0, 0};
        const uint16_t *e = &ex[(size_t)ft * N];
        for (int i = 0; i < ytot; ++i) for (int r = 0; r < 4; ++r) ref[r] += (long long)W[(size_t)i * 4 + r] * e[i];
        int dref = 0;
        for (int r = 0; r < 4; ++r) { rmism += ref[r] != acc[r]; dref |= (ref[r] > 0) << r; }
        rmism += dref != decisions;
        rchecked += 5;
      }
    }
  }
  const double wall = us(w0, now()), cpu = (cpu_s() - c0) / frames * 1e6;
  if (o.srv) serve_stop();
  wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]);
  if (o.hdr)
    printf("label,mode,sched,units,slots,k,k_eff,chunk,paced,frames,mhz,cyc,ens,ro,lat_p50,lat_p99,lat_max,period_us,cpu_per_frame_us,work_per_frame_us,"
           "calls_per_frame,merged_per_frame,polls_per_frame,checked,mismatches,avg_checked,avg_mismatches,ro_checked,ro_mismatches\n");
  printf("%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.0f,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f,%.0f,%lld,%lld,%lld,%lld,%lld,%lld\n",
         label.c_str(), ens ? "ens" : "single", (o.sched + (o.srv ? "+srv" : "") + (o.rok ? "+rok" : "") + (o.clkauto ? "+clk" : "")).c_str(), U, N, batch ? 1 : o.k, ke, c, stream ? 1 : o.paced, frames, o.mhz, o.cyc, kens, o.ro,
         pct(lat, 0.5), pct(lat, 0.99), *std::max_element(lat.begin(), lat.end()), wall / frames, cpu, work / frames,
         (double)calls / frames, (double)merged / frames, (double)g_polls / frames, checked, mism, achecked, amism, rchecked, rmism);
  fflush(stdout);
  if (mism || amism || rmism) { fprintf(stderr, "OUTPUT MISMATCH (%lld raw, %lld averaged, %lld readout)\n", mism, amism, rmism); return 1; }
  return 0;
}

// ---- GPU run G3c: streaming with the state in DDR (kernel v4 built with SG_V4_DDR; opts need v4=3).
//   sagru_host2 ddr <ctrl_hex> <golden_dir> <tag> <N> <frames> <label> [opts]      (k=, clkauto=, id=, hdr=)
// N may exceed the on-chip capacity: the kernel keeps only the chunk it works on (and the next one) on chip and
// reads and writes the state records in DDR itself. Needs a second DMA buffer /dev/udmabuf1 that holds the inputs
// (2 bytes per neuron), the outputs (2) and the state records (32).
// Single bank (bank 0), doorbell mode, chunks released on the streaming schedule. Inputs and expected outputs
// are the golden traces repeated with period G (the number of golden neurons); they are not expanded to N in
// memory. Every clean neuron's output is checked in every frame, chunk by chunk as it is read; the check of the
// last chunk comes after the latency sample is taken. The state records are zeroed at the start and at every
// wrap of the traces (the kernel is stopped and flushed for that).
// Latency: release of the last chunk -> its outputs in host memory. The row also gives the kernel's count of late
// chunks (chunks released before their state was on chip).
static int measure_ddr(const std::string &d, const std::string &t, int N, int frames, const std::string &label, const Opts &o) {
  if (g_v4 < 3) { fprintf(stderr, "ddr needs a kernel with SG_V4_DDR (v4=3)\n"); return 2; }
  mat Pm = load(d + "/" + t + "_payload.txt");
  mat Xg = load(d + "/" + t + "_x.txt"), Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"), Rs = load(d + "/" + t + "_reset.txt");
  const int T = (int)Xg.size(), G = (int)Xg[0].size();
  std::vector<uint8_t> clean(G, 1);
  for (int f = 0; f < T; ++f) for (int i = 0; i < G; ++i) if (B[f][i] || Rs[f][i]) clean[i] = 0;
  // chunks
  const int c = 8 * ((N + 8 * o.k - 1) / (8 * o.k)), ke = (N + c - 1) / c;
  if (c > (int)NMAX / 2) { fprintf(stderr, "chunk of %d slots exceeds half the on-chip memory (%d): use a larger k\n", c, (int)NMAX / 2); return 2; }
  // one period-G row per frame, long enough for any chunk at any phase
  const int L = ((c + G - 1) / G + 1) * G;
  std::vector<int16_t> rowx((size_t)T * L);
  std::vector<uint16_t> rowy((size_t)T * L);
  std::vector<uint8_t> rowm(L);
  for (int j = 0; j < L; ++j) rowm[j] = clean[j % G];
  for (int f = 0; f < T; ++f) for (int j = 0; j < L; ++j) { rowx[(size_t)f * L + j] = (int16_t)Xg[f][j % G]; rowy[(size_t)f * L + j] = (uint16_t)Yg[f][j % G]; }
  long long per_frame = 0;
  for (int i = 0; i < N; ++i) per_frame += clean[i % G];
  // the big DMA buffer: x | y | state records
  const size_t xb = (((size_t)N * 2 + 4095) / 4096) * 4096, stb = (size_t)N * 32, need = 2 * xb + stb;
  size_t have = 0;
  { std::ifstream f("/sys/class/u-dma-buf/udmabuf1/size"); f >> have; }
  if (have < need) { fprintf(stderr, "/dev/udmabuf1 has %zu bytes, %zu needed\n", have, need); return 2; }
  uint64_t bphys = 0;
  { std::ifstream f("/sys/class/u-dma-buf/udmabuf1/phys_addr"); std::string s; f >> s; bphys = strtoull(s.c_str(), nullptr, 16); }
  { int sfd = open("/sys/class/u-dma-buf/udmabuf1/sync_mode", O_WRONLY); if (sfd < 0 || write(sfd, "2", 1) != 1) { perror("udmabuf1 sync_mode"); return 2; } close(sfd); }
  const int wfd = open("/dev/udmabuf1", O_RDWR | O_SYNC), cfd = open("/dev/udmabuf1", O_RDWR);
  if (wfd < 0 || cfd < 0 || !bphys) { perror("/dev/udmabuf1"); return 2; }
  uint8_t *bw = (uint8_t *)mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_SHARED, wfd, 0);      // write-combining
  uint8_t *bc = (uint8_t *)mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_SHARED, cfd, 0);      // cacheable
  if (bw == MAP_FAILED || bc == MAP_FAILED) { perror("mmap udmabuf1"); return 2; }
  int16_t *x = (int16_t *)bw;
  const uint16_t *y = (const uint16_t *)(bc + xb);
  uint8_t *st = bw + 2 * xb;
  const uint64_t x_phys = bphys, y_phys = bphys + xb, st_phys = bphys + 2 * xb;

  for (int b = 0; b < (int)Pm.size() && b < 8; ++b) load_bank(Pm, b, b);
  uint32_t released = 0x7ffffff0u;
  auto serve_start = [&] {
    wr64(A_X, x_phys); wr64(A_Y, y_phys); wr64(A_STR, st_phys); wr64(A_STW, st_phys);
    wr(A_N, N); wr(A_NSTART, 0); wr(A_ARG, ke); wr(A_H, 0); wr(A_CHUNKN, c); wr(A_RELEASED, released);
    wr(A_ROMODE, 0); wr(A_DDR, 1); wr(A_CLKAUTO, o.clkauto);
    wr(A_CMD, SERVE_RESET);
    asm volatile("dsb sy" ::: "memory");
    wr(A_CTRL, 1);
    { const tp t0 = now(); while (!(rd(A_CTRL) & 0x2)) { if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: serve reset, ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); } } }
    wr(A_CMD, SERVE);
    asm volatile("dsb sy" ::: "memory");
    wr(A_CTRL, 0x81);
  };
  auto serve_stop = [&](bool flush) -> long long {                     // returns the kernel's count of late chunks
    wr(A_CTRL, 0);
    const tp t0 = now();
    while (!(rd(A_CTRL) & 0x4)) { if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: kernel not idle, ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); } }
    (void)rd(A_CTRL);
    const long long late = rd(A_LATE);                                  // read before the reset clears it
    if (flush) {                                                         // write back what is still on chip
      wr(A_CMD, SERVE_RESET);
      asm volatile("dsb sy" ::: "memory");
      wr(A_CTRL, 1);
      const tp t1 = now();
      while (!(rd(A_CTRL) & 0x2)) { if (us(t1, now()) > 2e7) { fprintf(stderr, "timeout: flush, ap_ctrl 0x%x\n", rd(A_CTRL)); exit(3); } }
    }
    return late;
  };
  auto zero_state = [&] { memset(st, 0, stb); asm volatile("dsb sy" ::: "memory"); };
  zero_state();
  serve_start();

  std::vector<uint16_t> ypriv(c + 16);
  std::vector<double> lat;
  long long checked = 0, mism = 0, merged = 0, calls = 0, late_total = 0;
  double work = 0;
  auto check = [&](int ft, int a, int n) {                               // chunk [a, a + n) of frame ft, already in ypriv
    const int ph = a % G;
    const uint16_t *e = &rowy[(size_t)ft * L + ph];
    const uint8_t *mk = &rowm[ph];
    long long mm = 0, ck = 0;
    for (int i = 0; i < n; ++i) { mm += (ypriv[i] != e[i]) & mk[i]; ck += mk[i]; }
    mism += mm; checked += ck;
  };
  auto chunk_n = [&](int j) { return std::min(N, (j + 1) * c) - j * c; };
  const auto period = std::chrono::nanoseconds(33333333);
  const double dt_ns = 33333333.0 / ke;
  auto rel_time = [&](tp t_frame, int j) { return t_frame + std::chrono::nanoseconds((long long)(j * dt_ns)); };
  tp next = now() + std::chrono::milliseconds(50);
  const double c0 = cpu_s();
  const tp w0 = now();
  for (int f = 0; f < frames; ++f) {
    const int ft = f % T;
    if (ft == 0 && f > 0) {                                              // traces wrap: every state back to zero
      late_total += serve_stop(true);
      zero_state();
      serve_start();
      next = std::max(next, now()) + 4 * period;
    }
    const tp t_frame = next;
    const uint32_t base = released;
    int done = 0, readn = 0;
    tp t_last = t_frame;
    auto read_one = [&](int j, bool last) {
      const int a = j * c, n = chunk_n(j);
      dc_invalidate(y + a, (size_t)n * 2);
      memcpy(ypriv.data(), y + a, (size_t)n * 2);
      if (last) t_last = now();
      check(ft, a, n);
    };
    while (done < ke) {
      const tp rt = rel_time(t_frame, done);
      const double gap = us(now(), rt);
      if (gap > 150) std::this_thread::sleep_until(rt - std::chrono::microseconds(60));
      else if (gap > 45) { timespec ts; ts.tv_sec = 0; ts.tv_nsec = 5000; clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, nullptr); }
      while (now() < rt) {}
      const tp a0 = now();
      const int rel = std::min(ke, (int)(std::chrono::duration<double, std::nano>(a0 - t_frame).count() / dt_ns) + 1);
      merged += rel - done - 1;
      const int a = done * c, n = std::min(N, rel * c) - a;
      memcpy(x + a, &rowx[(size_t)ft * L + a % G], (size_t)std::min(n, L - G) * 2);
      for (int q = L - G; q < n; q += L - G)                              // merged chunks: more than one row length
        memcpy(x + a + q, &rowx[(size_t)ft * L + (a + q) % G], (size_t)std::min(n - q, L - G) * 2);
      asm volatile("dsb sy" ::: "memory");
      released += (uint32_t)(rel - done);
      wr(A_RELEASED, released);
      ++calls;
      done = rel;
      const tp td = now();
      for (long spins = 0;; ++spins) {                                   // outputs of every chunk the kernel has finished
        const int fin = (int)(rd(A_DONE) - base);
        while (readn < fin) { read_one(readn, readn == ke - 1); ++readn; }
        if (done < ke || readn >= ke) break;
        if (spins % 4096 == 4095 && us(td, now()) > 2e7) {
          fprintf(stderr, "timeout: doorbell (ddr), released %u done %u late %u ap_ctrl 0x%x\n", released, rd(A_DONE), rd(A_LATE), rd(A_CTRL));
          wr(A_CTRL, 0); exit(3);
        }
      }
      work += us(a0, now());
    }
    lat.push_back(us(rel_time(t_frame, ke - 1), t_last));
    next = t_frame + period;
  }
  const double wall = us(w0, now()), cpu = (cpu_s() - c0) / frames * 1e6;
  late_total += serve_stop(true);
  wr(A_DDR, 0);
  wr64(A_X, buf_phys + OFF_X[0]); wr64(A_Y, buf_phys + OFF_Y[0]);
  munmap(bw, need); munmap(bc, need);
  close(wfd); close(cfd);
  if (o.hdr)
    printf("label,mode,sched,units,slots,k,k_eff,chunk,paced,frames,mhz,cyc,ens,ro,lat_p50,lat_p99,lat_max,period_us,cpu_per_frame_us,work_per_frame_us,"
           "calls_per_frame,merged_per_frame,polls_per_frame,checked,mismatches,avg_checked,avg_mismatches,ro_checked,ro_mismatches,late_chunks\n");
  printf("%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.3f,%.0f,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f,%.0f,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
         label.c_str(), "single", (std::string("stream+srv+ddr") + (o.clkauto ? "+clk" : "")).c_str(), N, N, o.k, ke, c, 1, frames, o.mhz, o.cyc, 0, 0,
         pct(lat, 0.5), pct(lat, 0.99), *std::max_element(lat.begin(), lat.end()), wall / frames, cpu, work / frames,
         (double)calls / frames, (double)merged / frames, 0.0, checked, mism, 0LL, 0LL, 0LL, 0LL, late_total);
  fflush(stdout);
  (void)per_frame;
  if (mism) { fprintf(stderr, "OUTPUT MISMATCH (%lld)\n", mism); return 1; }
  return 0;
}

// Kernel v3 functional check on the board (the testbench's configurations against the same golden files).
static int verify_v3(const std::string &d, const std::string &t, const std::string &label) {
  const mat Xg = load(d + "/" + t + "_x.txt"), Yg = load(d + "/" + t + "_y.txt"), B = load(d + "/" + t + "_bank.txt"),
            R = load(d + "/" + t + "_reset.txt"), Pm = load(d + "/" + t + "_payload.txt");
  const int T = (int)Xg.size(), N = (int)Xg[0].size(), NB = (int)Pm.size();
  std::vector<uint8_t> m(NMAX + 16);
  std::vector<int16_t> xb(NMAX);
  std::vector<uint16_t> yb(NMAX);
  long long total = 0, calls = 0;
  auto call = [&](int cmd, int arg, int n, int n_start, int ens) {
    start(cmd, arg, n, 0, 0, false, n_start, ens);
    wait_done(now(), 0);
    ++calls;
  };
  auto map = [&](int cmd, int n, int n_start) { memcpy(M(), m.data(), n); memset(M() + n, 0, (16 - n % 16) % 16); call(cmd, 0, n, n_start, 0); };
  auto bank = [&](int src, int dst) { for (size_t i = 0; i < Pm[src].size(); ++i) P()[i] = Pm[src][i]; call(LOAD_BANK, dst, 0, 0, 0); };
  auto frame = [&](int nx, int ny, int n, int n_start, int ens) {
    memcpy(X(0), xb.data(), (size_t)nx * 2);
    if (in_cached) dc_clean(X(0), (size_t)nx * 2);
    call(RUN_FRAME, 0, n, n_start, ens);
    if (out_cached) dc_invalidate(Y(0), (size_t)ny * 2);
    memcpy(yb.data(), Y(0), (size_t)ny * 2);
  };
  auto report = [&](const char *cfg, long long checked, long long mism) {
    printf("v3verify,%s,%s,frames,%d,checked,%lld,mismatches,%lld\n", label.c_str(), cfg, T, checked, mism);
    total += mism;
  };
  {                                                                     // ---- cfg 0: prefetch scenario at address 0
    long long checked = 0, mism = 0;
    std::fill(m.begin(), m.begin() + N, 0x80); map(RESET_STATE, N, 0);
    bank(0, 0); bank(1, 1);
    for (int i = 0; i < N; ++i) m[i] = (uint8_t)B[0][i];
    map(SET_BANKMAP, N, 0);
    for (int f = 0; f < T; ++f) {
      if (f == 100) bank(0, 3);
      if (f == 200) bank(2, 2);
      if (f == 250) for (int k = 3; k < NB; ++k) bank(k, k);
      bool ar = false, as = false;
      for (int i = 0; i < N; ++i) { ar |= R[f][i] != 0; as |= f > 0 && B[f][i] != B[f - 1][i]; }
      if (ar) { for (int i = 0; i < N; ++i) m[i] = R[f][i] ? 0x80 : 0; map(RESET_STATE, N, 0); }
      if (as) { for (int i = 0; i < N; ++i) m[i] = (uint8_t)B[f][i]; map(SET_BANKMAP, N, 0); }
      for (int i = 0; i < N; ++i) xb[i] = (int16_t)Xg[f][i];
      frame(N, N, N, 0, 0);
      for (int i = 0; i < N; ++i) { ++checked; mism += yb[i] != (uint16_t)Yg[f][i]; }
    }
    report("cfg0_prefetch_8banks", checked, mism);
  }
  {                                                                     // ---- cfg 3: start offset, several passes per frame
    long long checked = 0, mism = 0;
    const int BASE = (int)NMAX - N - 3;
    std::fill(m.begin(), m.begin() + NMAX, 0x80); map(RESET_STATE, (int)NMAX, 0);
    for (int k = 0; k < NB; ++k) bank(k, k);
    for (size_t i = 0; i < NMAX; ++i) m[i] = (uint8_t)((i * 5 + 1) % NB);
    map(SET_BANKMAP, (int)NMAX, 0);
    for (int i = 0; i < N; ++i) m[i] = (uint8_t)B[0][i];
    map(SET_BANKMAP, N, BASE);
    for (int f = 0; f < T; ++f) {
      const int s1 = (f * 7) % (N + 1), s2 = s1 + (f * 11) % (N - s1 + 1);
      const int bnd[4] = {0, s1, s2, N};
      for (int q = 0; q < 3; ++q) {
        const int lo = bnd[q], n = bnd[q + 1] - bnd[q];
        if (n <= 0) continue;
        bool ar = false, as = false;
        for (int i = 0; i < n; ++i) { ar |= R[f][lo + i] != 0; as |= f > 0 && B[f][lo + i] != B[f - 1][lo + i]; }
        if (ar) { for (int i = 0; i < n; ++i) m[i] = R[f][lo + i] ? 0x80 : 0; map(RESET_STATE, n, BASE + lo); }
        if (as) { for (int i = 0; i < n; ++i) m[i] = (uint8_t)B[f][lo + i]; map(SET_BANKMAP, n, BASE + lo); }
        for (int i = 0; i < n; ++i) xb[i] = (int16_t)Xg[f][lo + i];
        frame(n, n, n, BASE + lo, 0);
        for (int i = 0; i < n; ++i) { ++checked; mism += yb[i] != (uint16_t)Yg[f][lo + i]; }
      }
    }
    report("cfg3_offset_passes", checked, mism);
  }
  if (g_v3 >= 2) {                                                      // ---- cfg 4 / 5: ensemble modes
    const mat EX = load(d + "/" + t + "_ex.txt"), EY = load(d + "/" + t + "_ey.txt"), EA = load(d + "/" + t + "_eavg.txt"),
              ER = load(d + "/" + t + "_ereset.txt");
    const int NR = (int)EX[0].size(), EB = 57000;                       // ROI r at slots EB + 3r (ROI address 19000 + r)
    for (int cfg = 4; cfg <= 5; ++cfg) {
      long long checked = 0, mism = 0;
      std::fill(m.begin(), m.begin() + NMAX, 0x80); map(RESET_STATE, (int)NMAX, 0);
      for (int k = 0; k < NB; ++k) bank(k, k);
      for (int i = 0; i < 3 * NR; ++i) m[i] = (uint8_t)(1 + i % 3);
      map(SET_BANKMAP, 3 * NR, EB);
      for (int f = 0; f < T; ++f) {
        const int mode = (cfg == 4 || f % 10 == 9) ? 1 : 2;
        const int split = (f % 3 == 1) ? 1 + f % (NR - 1) : NR;
        const int bnd[3] = {0, split, NR};
        for (int q = 0; q < 2; ++q) {
          const int lo = bnd[q], nr = bnd[q + 1] - bnd[q];
          if (nr <= 0) continue;
          bool ar = false;
          for (int r = 0; r < nr; ++r) ar |= ER[f][lo + r] != 0;
          if (ar) { for (int i = 0; i < 3 * nr; ++i) m[i] = ER[f][lo + i / 3] ? 0x80 : 0; map(RESET_STATE, 3 * nr, EB + 3 * lo); }
          for (int r = 0; r < nr; ++r) xb[r] = (int16_t)EX[f][lo + r];
          const int ny = mode == 2 ? nr : 3 * nr;
          frame(nr, ny, 3 * nr, EB + 3 * lo, mode);
          for (int i = 0; i < ny; ++i) { ++checked; mism += yb[i] != (uint16_t)(mode == 2 ? EA[f][lo + i] : EY[f][3 * lo + i]); }
        }
      }
      report(cfg == 4 ? "cfg4_ens_forward" : "cfg5_ens_combine", checked, mism);
    }
  }
  printf("v3verify,%s,total,calls,%lld,mismatches,%lld,%s\n", label.c_str(), calls, total, total ? "V3 RESULT FAIL" : "V3 RESULT PASS");
  return total ? 1 : 0;
}

static int maptime(int N, const std::string &label) {
  std::vector<double> tb, tr;
  memset(M(), 0, ((size_t)N + 15) / 16 * 16);
  for (int i = 0; i < 200; ++i) { tb.push_back(run(SET_BANKMAP, 0, N)); tr.push_back(run(RESET_STATE, 0, N)); }
  printf("maptime,%s,N,%d,bankmap_p50_us,%.1f,bankmap_p99_us,%.1f,reset_p50_us,%.1f,reset_p99_us,%.1f\n", label.c_str(), N,
         pct(tb, 0.5), pct(tb, 0.99), pct(tr, 0.5), pct(tr, 0.99));
  return 0;
}

// Leave the kernel as a v2 host program expects it: the v3 registers are not reset by a call, so an ensemble mode or
// a start offset left behind would silently change what the next (v2) program gets.
static void finish() {
  if (g_v3 >= 1) wr(A_NSTART, 0);
  if (g_ens_reg) wr(A_ENS, 0);
  if (g_v4 >= 1) wr(A_CLKAUTO, 0);
  if (g_v4 >= 2) wr(A_ROMODE, 0);
  if (g_v4 >= 3) wr(A_DDR, 0);
  if (uio_fd >= 0) { wr(A_GIE, 0); clear_isr(); }
}

// Before any work (GPU run, section 3): clear the mode registers a previous program may have left set, and, when an
// expected build ID is given, make sure the loaded bitstream is the one this run means to use.
static void prepare(const Opts &o) {
  g_ens_reg = g_v3 >= 2 || o.id != 0;
  g_v4 = o.v4;
  if (g_v4 >= 1) {                                                      // a serve loop left running by a program that died
    wr(A_CTRL, 0);
    const tp t0 = now();
    while (!(rd(A_CTRL) & 0x4)) { if (us(t0, now()) > 5e6) { fprintf(stderr, "timeout: kernel not idle at start\n"); exit(3); } }
    (void)rd(A_CTRL);
    wr(A_CLKAUTO, 0);
  }
  if (g_v4 >= 2) wr(A_ROMODE, 0);
  if (g_v4 >= 3) wr(A_DDR, 0);
  if (g_v3 >= 1) wr(A_NSTART, 0);
  if (g_ens_reg) wr(A_ENS, 0);
  if (o.id) {
    const Wait w = g_wait;
    g_wait.mode = 0;
    start(SG_NOP, 0, 0);
    wait_done(now(), 0);
    g_wait = w;
    const uint32_t got = rd(A_BUILD_ID);
    if (got != o.id) { fprintf(stderr, "BUILD ID MISMATCH: the bitstream reports 0x%08x, expected 0x%08x\n", got, o.id); exit(4); }
    fprintf(stderr, "build id 0x%08x ok\n", got);
  }
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: see the header of sagru_host2.cpp\n"); return 2; }
  const std::string mode = argv[1];
  if (mode == "v3" && argc >= 6) {
    const Opts o = parse(argc > 6 ? argv[6] : "", false);
    g_v3 = o.v3 ? o.v3 : 1;
    g_wait.mode = o.wait == "irq" ? 2 : 0;
    setup(argv[2], o.buf, o.wait == "irq" ? (o.uio.empty() ? "auto" : o.uio) : "");
    prepare(o);
    const int rc = verify_v3(argv[3], argv[4], argv[5]);
    finish();
    return rc;
  }
  if (mode == "maptime") {
    const Opts o = parse(argc > 5 ? argv[5] : "", false);
    g_v3 = o.v3;
    setup(argv[2], o.buf, "");
    prepare(o);
    const int rc = maptime(atoi(argv[3]), argv[4]);
    finish();
    return rc;
  }
  if (mode == "ddr" && argc >= 8) {
    const Opts o = parse(argc > 8 ? argv[8] : "", false);
    g_v3 = o.v3 ? o.v3 : 1;
    setup(argv[2], "mixed", "");
    prepare(o);
    const int rc = measure_ddr(argv[3], argv[4], atoi(argv[5]), atoi(argv[6]), argv[7], o);
    finish();
    return rc;
  }
  if ((mode == "stream" && argc >= 8) || (mode == "streamens" && argc >= 9)) {
    const bool e = mode == "streamens";
    const Opts o = parse(argc > (e ? 9 : 8) ? argv[e ? 9 : 8] : "", e);
    g_v3 = o.v3;
    g_wait.mode = o.wait == "hybrid" ? 1 : 0; g_wait.margin_us = o.hyb;
    setup(argv[2], o.buf, "");
    prepare(o);
    const int rc = e ? measure_stream(true, argv[3], argv[4], argv[5], atoi(argv[6]), atoi(argv[7]), argv[8], o)
                     : measure_stream(false, argv[3], argv[4], "", atoi(argv[5]), atoi(argv[6]), argv[7], o);
    finish();
    return rc;
  }
  if (argc < 9) { fprintf(stderr, "usage: see the header of sagru_host2.cpp\n"); return 2; }
  if (mode == "prof") {
    const Opts o = parse(argc > 9 ? argv[9] : "", false);
    g_v3 = o.v3;
    g_wait.mode = o.wait == "hybrid" ? 1 : o.wait == "irq" ? 2 : 0; g_wait.margin_us = o.hyb;
    setup(argv[2], o.buf, o.wait == "irq" ? (o.uio.empty() ? "auto" : o.uio) : "");
    prepare(o);
    const int rc = measure(false, argv[3], argv[4], "", atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), argv[8], o);
    finish();
    return rc;
  }
  if (mode == "ens" && argc >= 10) {
    const Opts o = parse(argc > 10 ? argv[10] : "", true);
    g_v3 = o.v3;
    g_wait.mode = o.wait == "hybrid" ? 1 : o.wait == "irq" ? 2 : 0; g_wait.margin_us = o.hyb;
    setup(argv[2], o.buf, o.wait == "irq" ? (o.uio.empty() ? "auto" : o.uio) : "");
    prepare(o);
    const int rc = measure(true, argv[3], argv[4], argv[5], atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), argv[9], o);
    finish();
    return rc;
  }
  fprintf(stderr, "bad arguments\n");
  return 2;
}
