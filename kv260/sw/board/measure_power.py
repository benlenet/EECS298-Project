"""SOM power on the KV260 (INA260 on the SOM: PS + PL + DDR, not the carrier) for the FPGA kernel and the A53 baseline.

Each condition runs about 20 s while a sampler on the board reads hwmon `ina260_u14` power1_input (uW) at 5 Hz:
  idle            spikgru app loaded, nothing running
  fpga_paced_N    spikgru_host bench, paced at 30 Hz (the deployment mode), N = 10,000 and 57,344
  fpga_b2b_N      spikgru_host bench back to back, N = 10,000 and 57,344 (host on core 3 at real-time priority)
  cpu4_b2b_10000  A53 C++ float32 baseline (gru_mt, OpenMP, 4 threads) back to back, N = 10,000 (it cannot do 30 Hz
                  at 57,344; paced mode does not exist in that program)
Energy per frame = mean power x frame time (whole SOM) and (mean - idle) x frame time (increment). Label [board].
Workloads run in /tmp/sg_power so the measured per-frame files in the host folder stay untouched.

usage: KRIA_PW=... python sw/board/measure_power.py -> results/board_power.csv, results/logs/board_power.log
"""
import csv
import datetime as dt
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

HOST = "/home/ubuntu/spikgru/host"
CPP = "/home/ubuntu/spikgru/baselines_cpp"
RT = "taskset -c 3 chrt -f 50 "
BENCH = RT + HOST + "/spikgru_host bench 0xA0000000 " + HOST + "/golden h16d8relu_w12h12 %d %d %d"

CONDITIONS = [  # name, command (None = idle), frames, frame time source
    ("idle", None),
    ("fpga_paced_10000", BENCH % (600, 1, 10000)),
    ("fpga_paced_57344", BENCH % (600, 1, 57344)),
    ("fpga_b2b_10000", BENCH % (50000, 0, 10000)),
    ("fpga_b2b_57344", BENCH % (9000, 0, 57344)),
    ("cpu4_b2b_10000", "cd %s && ./gru_mt data 900 4 10000" % CPP),
]

SAMPLE = r"""
H=$(for d in /sys/class/hwmon/hwmon*; do [ "$(cat $d/name)" = ina260_u14 ] && echo $d; done)
mkdir -p /tmp/sg_power && cd /tmp/sg_power
( while :; do echo "S $(date +%%s.%%N) $(cat $H/power1_input)"; sleep 0.2; done ) &
SP=$!
a=$(date +%%s.%%N)
%(work)s
b=$(date +%%s.%%N)
kill $SP
echo "T $a $b"
"""


def main():
    cli = remote.connect()
    rows, log = [], []
    try:
        log.append(remote.run(cli, "uname -r; cat /proc/loadavg; echo apt_running $(pgrep -c -f 'unattended-upgrade|apt-get|dpkg'); "
                                   "xmutil listapps | grep spikgru; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
                              sudo=True, echo=False)[1])
        for name, cmd in CONDITIONS:
            work = "sleep 20" if cmd is None else cmd
            rc, o, e = remote.run(cli, SAMPLE % dict(work=work), sudo=True, timeout=600, echo=False)
            samples = [int(l.split()[2]) / 1e6 for l in o.splitlines() if l.startswith("S ") and len(l.split()) == 3]
            t = next((l.split() for l in o.splitlines() if l.startswith("T ")), None)
            secs = float(t[2]) - float(t[1]) if t else float("nan")
            out = [l for l in o.splitlines() if not l.startswith(("S ", "T "))]
            rows.append(dict(condition=name, seconds=round(secs, 2), samples=len(samples), mean_w=round(st.mean(samples), 3),
                             p10_w=round(sorted(samples)[len(samples) // 10], 3), p90_w=round(sorted(samples)[9 * len(samples) // 10], 3),
                             rc=rc))
            log.append("== %s (rc %d): %d samples, mean %.3f W over %.1f s\n%s%s" % (name, rc, len(samples), rows[-1]["mean_w"], secs,
                                                                                 "\n".join(out[-8:]), ("\n[stderr] " + e) if e.strip() else ""))
            print(log[-1], flush=True)
    finally:
        cli.close()
    with open(ROOT / "results" / "board_power.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "results" / "logs" / "board_power.log").write_text("date %s\n%s\n" % (dt.datetime.now().isoformat(timespec="seconds"),
                                                                                "\n".join(log)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
