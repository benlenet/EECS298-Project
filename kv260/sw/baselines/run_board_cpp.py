"""Compiled float32 C++ baseline on the KV260's A53 (gru_cpu.cpp): 1 thread and 4 threads (OpenMP).

usage: python sw/baselines/run_board_cpp.py [--n 100 1000 10000 30000] [--frames 600]
Outputs: results/baselines_a53_cpp.csv, results/logs/baselines_a53_cpp.log. Refuses to time a busy board.
"""
import argparse
import csv
import datetime as dt
import io
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

RDIR = "/home/ubuntu/spikgru/baselines_cpp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[100, 1000, 10000, 30000])
    ap.add_argument("--frames", type=int, default=600)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        st = Path(td)
        subprocess.run([sys.executable, str(ROOT / "sw" / "baselines" / "export_cpu_bench.py"), str(st / "data")], check=True)
        (st / "gru_cpu.cpp").write_bytes((ROOT / "sw" / "baselines" / "gru_cpu.cpp").read_bytes())
        cli = remote.connect()
        try:
            load = float(remote.run(cli, "cut -d' ' -f1 /proc/loadavg", echo=False)[1])
            if load > 0.5:
                raise SystemExit("board is busy (load %.2f); not timing" % load)
            remote.run(cli, "rm -rf %s && mkdir -p %s" % (RDIR, RDIR), echo=False)
            remote.put(cli, st, RDIR)
            env = remote.run(cli, "echo governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) "
                                  "freq_khz $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq); g++ --version | head -1",
                             echo=False)[1]
            b1 = "cd %s && g++ -std=c++14 -O3 -mcpu=cortex-a53 gru_cpu.cpp -o gru_1t" % RDIR
            b4 = "cd %s && g++ -std=c++14 -O3 -mcpu=cortex-a53 -fopenmp gru_cpu.cpp -o gru_mt" % RDIR
            rb1, rb4 = remote.run(cli, b1 + " 2>&1", timeout=900, echo=False), remote.run(cli, b4 + " 2>&1", timeout=900, echo=False)
            ns = " ".join(map(str, a.n))
            r1 = remote.run(cli, "cd %s && ./gru_1t data %d 1 %s" % (RDIR, a.frames, ns), timeout=7200, echo=False)
            r4 = remote.run(cli, "cd %s && ./gru_mt data %d 4 %s" % (RDIR, a.frames, ns), timeout=7200, echo=False)
        finally:
            cli.close()
    rows = []
    for r in (r1, r4):
        if r[0] == 0:
            rows += list(csv.DictReader(io.StringIO(r[1])))
    if rows:
        with open(ROOT / "results" / "baselines_a53_cpp.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    log = "date %s\n%s\n$ %s\n%s rc %d\n$ %s\n%s rc %d\n1 thread:\n%s%s rc %d\n4 threads:\n%s%s rc %d\n" % (
        dt.datetime.now().isoformat(timespec="seconds"), env.strip(), b1, rb1[1], rb1[0], b4, rb4[1], rb4[0],
        r1[1], r1[2], r1[0], r4[1], r4[2], r4[0])
    (ROOT / "results" / "logs" / "baselines_a53_cpp.log").write_text(log, encoding="utf-8")
    print(log)
    return 0 if (r1[0] == 0 and r4[0] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
