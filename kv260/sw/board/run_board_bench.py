"""On-board measurements of the SpikGRU bitstream (app `spikgru` already loaded with xmutil, u-dma-buf loaded).

Runs on the KV260 through sw/board/remote.py, after checking that the board is idle:
  1. platform facts: PL clock 0 rate, loaded app, CPU governor/frequency, load average
  2. spikgru_host verify      (bit-exact replay of the golden stream)
  3. spikgru_host l01         (L0/L1 switch costs) at N = 1,000, 10,000, 57,344
  4. spikgru_host bench, back to back (paced 0) and paced at 30 Hz (paced 1)
  5. power: `xmutil xlnx_platformstats -p` (if the image has it) while idle and during a paced N = 57,344 run
Outputs: results/board_bench_<label>.csv, results/board_l01_<label>.csv, results/board_frames_<label>.csv (per-frame
latencies for the histograms), results/logs/board_bench_<label>.log. Label [board].

usage: KRIA_PW=... python sw/board/run_board_bench.py --label 200mhz [--frames 600] [--paced-frames 300] [--rt]
  --rt runs the host program on core 3 at real-time priority (taskset -c 3 chrt -f 50), as a deployment would.
  --max-load raises the idle check; the log records the load and whether apt/unattended-upgrade was running.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

HOST = "/home/ubuntu/spikgru/host"
BASE = "0xA0000000"
TAG = "h16d8relu_w12h12"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--paced-frames", type=int, default=300)
    ap.add_argument("--n", nargs="+", type=int, default=[100, 1000, 10000, 30000, 57344])
    ap.add_argument("--max-load", type=float, default=0.6)
    ap.add_argument("--rt", action="store_true")
    a = ap.parse_args()
    cli = remote.connect()
    log = []
    try:
        load = float(remote.run(cli, "cut -d' ' -f1 /proc/loadavg", echo=False)[1])
        if load > a.max_load:
            raise SystemExit("board is busy (load %.2f); not timing" % load)
        facts = remote.run(cli, "grep -E ' pl0_ref ' /sys/kernel/debug/clk/clk_summary; xmutil listapps | grep -E 'spikgru' ; "
                                "echo governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) "
                                "freq_khz $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq); cat /proc/loadavg; uname -r; "
                                "echo apt_running $(pgrep -c -f 'unattended-upgrade|apt-get|dpkg') ; echo rt %d" % int(a.rt),
                           sudo=True, echo=False)[1]
        log.append("date %s\n%s" % (dt.datetime.now().isoformat(timespec="seconds"), facts))
        cmds = [
            ("verify", "./spikgru_host verify %s golden %s" % (BASE, TAG)),
            ("l01_1000", "./spikgru_host l01 %s golden %s 1000 200" % (BASE, TAG)),
            ("l01_10000", "./spikgru_host l01 %s golden %s 10000 200" % (BASE, TAG)),
            ("l01_57344", "./spikgru_host l01 %s golden %s 57344 100" % (BASE, TAG)),
            ("bench_free", "./spikgru_host bench %s golden %s %d 0 %s" % (BASE, TAG, a.frames, " ".join(map(str, a.n)))),
            ("bench_paced", "./spikgru_host bench %s golden %s %d 1 1000 57344" % (BASE, TAG, a.paced_frames)),
        ]
        pre = "taskset -c 3 chrt -f 50 " if a.rt else ""
        out = {}
        for name, c in cmds:
            rc, o, e = remote.run(cli, "cd %s && timeout 3600 %s%s" % (HOST, pre, c), sudo=True, timeout=4000, echo=False)
            out[name] = o
            log.append("$ %s\n%s%s[rc %d]" % (c, o, ("[stderr] " + e) if e.strip() else "", rc))
            print(log[-1], flush=True)
            if rc != 0:
                break
        # per-frame latencies written by the bench mode (frames_n<N>_p<paced>.csv)
        rc, lst, _ = remote.run(cli, "cd %s && ls frames_n*_p*.csv" % HOST, echo=False)
        frames = []
        for f in lst.split():
            tmp = ROOT / "results" / "logs" / ("_tmp_" + f)
            remote.get(cli, "%s/%s" % (HOST, f), tmp)
            lines = tmp.read_text().splitlines()
            frames += lines[1:] if frames else lines
            tmp.unlink()
        if frames:
            (ROOT / "results" / ("board_frames_%s.csv" % a.label)).write_text("\n".join(frames) + "\n")
        # power, if the image offers it: idle, then during a paced run at the largest N (the run's own output and
        # per-frame file are discarded: it runs in a scratch folder)
        pw = ("xmutil xlnx_platformstats -p 2>&1 | head -40; echo ===LOADED===; mkdir -p /tmp/sg_pw && cd /tmp/sg_pw && "
              "(%s%s/spikgru_host bench %s %s/golden %s 600 1 %d > /dev/null 2>&1 &) ; sleep 8; "
              "xmutil xlnx_platformstats -p 2>&1 | head -40; wait" % (pre, HOST, BASE, HOST, TAG, max(a.n)))
        rc, o, e = remote.run(cli, pw, sudo=True, timeout=600, echo=False)
        log.append("$ power (xmutil xlnx_platformstats -p, idle then during paced N = %d)\n%s%s[rc %d]" % (max(a.n), o, e, rc))
        print(log[-1], flush=True)
    finally:
        cli.close()
    res = ROOT / "results"
    l01 = [l for k in ("l01_1000", "l01_10000", "l01_57344") for l in out.get(k, "").splitlines()]
    if l01:
        hdr = l01[0]
        (res / ("board_l01_%s.csv" % a.label)).write_text("\n".join([hdr] + [l for l in l01 if l and l != hdr]) + "\n")
    bench = [l for k in ("bench_free", "bench_paced") for l in out.get(k, "").splitlines()]
    if bench:
        hdr = bench[0]
        (res / ("board_bench_%s.csv" % a.label)).write_text("\n".join([hdr] + [l for l in bench if l and l != hdr]) + "\n")
    (res / "logs" / ("board_bench_%s.log" % a.label)).write_text("\n".join(log) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
