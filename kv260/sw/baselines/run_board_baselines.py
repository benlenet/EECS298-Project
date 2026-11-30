"""Run the A53 baselines on the KV260 and fetch the results.

1. numpy float32 streaming GRU (gru_bench.py, same model and traces as the desktop run)
2. the bit-exact kernel C++ (bench_kernel.cpp + hls/src/spikgru_top.cpp) as ordinary software, -O3. This is the
   HLS model with ap_int emulation of arbitrary widths, not an optimised CPU implementation, so it is timed only
   at small N (--kernel-n) and says nothing about what hand-written fixed-point C on the A53 could do.
Both check their outputs before timing. Records the CPU governor and frequency next to the results.
Nothing else may run on the board meanwhile (the script refuses if the 1-minute load average is above 0.5).

usage: python sw/baselines/run_board_baselines.py [--n 100 1000 10000] [--frames 600]
Outputs: results/baselines_a53_numpy.csv, results/baselines_a53_kernelcpp.csv, results/logs/baselines_a53.log
"""
import argparse
import datetime as dt
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
sys.path.insert(0, str(ROOT / "hls" / "scripts"))
import remote  # noqa: E402
from board_csim import stage  # noqa: E402

RDIR = "/home/ubuntu/spikgru/baselines"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[100, 1000, 10000])
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--kernel-n", nargs="+", type=int, default=[100, 1000])
    ap.add_argument("--kernel-frames", type=int, default=100)
    ap.add_argument("--tag", default="h16d8relu_w12h12")
    a = ap.parse_args()
    nmax = max(a.kernel_n)
    with tempfile.TemporaryDirectory() as td:
        st = Path(td) / "stage"
        stage(a.tag, st)
        for f in ("gru_bench.py", "bench_model.npz", "bench_kernel.cpp"):
            shutil.copy(ROOT / "sw" / "baselines" / f, st / f)
        cli = remote.connect()
        try:
            rc, load, _ = remote.run(cli, "cut -d' ' -f1 /proc/loadavg", echo=False)
            if float(load.strip()) > 0.5:
                raise SystemExit("board is busy (load %s); not timing" % load.strip())
            remote.run(cli, "rm -rf %s && mkdir -p %s" % (RDIR, RDIR), echo=False)
            remote.put(cli, st, RDIR)
            env = remote.run(cli, "echo governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) "
                                  "freq_khz $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq); uname -srm; "
                                  "python3 -c 'import numpy; print(\"numpy\", numpy.__version__)'; g++ --version | head -1",
                             echo=False)[1]
            ns = " ".join(map(str, a.n))
            r1 = remote.run(cli, "cd %s && rm -f a53_numpy.csv && python3 gru_bench.py --modes numpy-stream --n %s --frames %d "
                                 "--label kv260-a53 --out a53_numpy.csv" % (RDIR, ns, a.frames), timeout=7200, echo=False)
            build = ("cd %s && g++ -std=c++14 -O3 -Wno-unknown-pragmas -DSG_NMAX=%d -Iap_include -Isrc bench_kernel.cpp "
                     "src/spikgru_top.cpp -o bench" % (RDIR, nmax))
            r2 = remote.run(cli, build + " 2>&1", timeout=1800, echo=False)
            kns = " ".join(map(str, a.kernel_n))
            r3 = remote.run(cli, "cd %s && ./bench golden %s %d %s > a53_kernelcpp.csv" % (RDIR, a.tag, a.kernel_frames, kns),
                            timeout=7200, echo=False) if r2[0] == 0 else (-1, "", "build failed")
            out = ROOT / "results"
            remote.get(cli, RDIR + "/a53_numpy.csv", out / "baselines_a53_numpy.csv")
            if r3[0] == 0:
                remote.get(cli, RDIR + "/a53_kernelcpp.csv", out / "baselines_a53_kernelcpp.csv")
        finally:
            cli.close()
    log = ("date %s\n%s\n$ gru_bench.py (numpy-stream)\n%s%s\nrc %d\n$ %s\n%s\nrc %d\n$ ./bench golden %s %d %s\n%s%s\nrc %d\n"
           % (dt.datetime.now().isoformat(timespec="seconds"), env.strip(), r1[1], r1[2], r1[0], build, r2[1], r2[0],
              a.tag, a.kernel_frames, kns, r3[1], r3[2], r3[0]))
    (ROOT / "results" / "logs" / "baselines_a53.log").write_text(log, encoding="utf-8")
    print(log)
    if r3[0] == 0:
        print((ROOT / "results" / "baselines_a53_kernelcpp.csv").read_text())
    return 0 if (r1[0] == 0 and r3[0] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
