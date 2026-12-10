"""Overnight O1: paced SOM power for the host data path variants (sagru_host2), same sensor and sampler as
sw/board/measure_power.py (INA260 on the SOM, hwmon `ina260_u14` power1_input, 5 Hz).

Every condition runs 1,200 frames paced at 30 Hz (40 s); only the samples of the last 30 s before the program ends
are used, so the program's start-up (reading the traces) is not in the mean. Idle is 30 s of nothing. Each condition
is bit-exact checked by the program itself (first pass over the traces); a mismatch fails the run. Label [board].

usage: KRIA_PW=... python sw/board/measure_power2.py [out_name [name=s|e:opts ...]]
  GPU run: more condition kinds, each optionally at a fixed PL clock ("@<MHz>", restored to 250 MHz afterwards):
    name=t<N>[@mhz]:opts   streaming / overlapped batch (sagru_host2 stream, N neurons, 1,200 frames)
    name=u[@mhz]:opts      the same for the delay ensemble (streamens, 19,114 ROIs)
    name=i[@mhz]:          30 s idle at that clock
  no arguments: the O1 conditions -> results/overnight/o1_power.csv, results/logs/o1_power.log
  out_name and conditions: idle, then each named condition (s = single bank prof, e = ensemble) with its options, then
  idle again -> results/overnight/<out_name>.csv
"""
import csv
import datetime as dt
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

HOST = "/home/ubuntu/sagru/host"
RT = "taskset -c 3 chrt -f 50 "
S = "cd " + HOST + " && " + RT + "./sagru_host2 prof 0xA0000000 golden h16d8relu_w12h12 57344 1200 1 %s %s"
E = "cd " + HOST + " && " + RT + "./sagru_host2 ens 0xA0000000 golden h16d8relu_w12h12_e6 stream/ens 19114 1200 1 %s %s"

TS = "cd " + HOST + " && " + RT + "./sagru_host2 stream 0xA0000000 golden h16d8relu_w12h12 %d 1200 %s %s"
TU = "cd " + HOST + " && " + RT + "./sagru_host2 streamens 0xA0000000 golden h16d8relu_w12h12_e6 stream/ens 19114 1200 %s %s"
SR = "/sys/devices/platform/axi/axi:clocking0/set_rate"

CONDITIONS = [
    ("idle", None),
    ("single_base_poll", S % ("pw_single_base", "hdr=1")),
    ("single_best_poll", S % ("pw_single_best_poll", "buf=mixed,in=copy")),
    ("single_best_hybrid", S % ("pw_single_best_hybrid", "buf=mixed,in=copy,wait=hybrid")),
    ("ens_base_poll", E % ("pw_ens_base", "")),
    ("ens_best_poll", E % ("pw_ens_best_poll", "buf=mixed,in=direct")),
    ("ens_best_hybrid", E % ("pw_ens_best_hybrid", "buf=mixed,in=direct,wait=hybrid")),
    ("idle_after", None),
]

SAMPLE = r"""
H=$(for d in /sys/class/hwmon/hwmon*; do [ "$(cat $d/name)" = ina260_u14 ] && echo $d; done)
( while :; do echo "S $(date +%%s.%%N) $(cat $H/power1_input)"; sleep 0.2; done ) &
SP=$!
a=$(date +%%s.%%N)
%(work)s
rc=$?
b=$(date +%%s.%%N)
kill $SP
echo "T $a $b $rc"
"""


def main():
    out_name = sys.argv[1] if len(sys.argv) > 1 else "o1_power"
    conds = CONDITIONS
    if len(sys.argv) > 2:                                   # extra conditions: name=mode:opts (mode s or e)
        conds = [("idle", None)]
        for a in sys.argv[2:]:
            name, rest = a.split("=", 1)
            mode, opts = rest.split(":", 1)
            mhz = None
            if "@" in mode:
                mode, mhz = mode.split("@")
            if mode == "i":
                cmd = "sleep 30"
            elif mode.startswith("t"):
                cmd = TS % (int(mode[1:] or 57344), "pw_" + name, opts)
            elif mode == "u":
                cmd = TU % ("pw_" + name, opts)
            else:
                cmd = (S if mode == "s" else E) % ("pw_" + name, opts)
            if mhz:
                cmd = "echo %d > %s; %s; rcw=$?; echo 250000000 > %s; (exit $rcw)" % (round(float(mhz) * 1e6), SR, cmd, SR)
            conds.append((name, cmd))
        conds.append(("idle_after", None))
    cli = remote.connect()
    rows, log = [], []
    try:
        log.append(remote.run(cli, "uname -r; cat /proc/loadavg; xmutil listapps | grep sagru; "
                                   "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", sudo=True, echo=False)[1])
        for name, cmd in conds:
            rc, o, e = remote.run(cli, SAMPLE % dict(work="sleep 30" if cmd is None else cmd), sudo=True, timeout=600, echo=False)
            t = next((l.split() for l in o.splitlines() if l.startswith("T ")), None)
            end = float(t[2])
            prc = int(t[3])
            samples = [int(l.split()[2]) / 1e6 for l in o.splitlines()
                       if l.startswith("S ") and len(l.split()) == 3 and end - 31.0 <= float(l.split()[1]) <= end - 1.0]
            line = [l for l in o.splitlines() if l.startswith("pw_")]
            f = line[-1].split(",") if line else []
            if f and len(f) > 2 and f[2] in ("stream", "overlap", "batch"):       # a measure_stream row: map to the prof columns
                g = [""] * 33
                g[21], g[22], g[25], g[27], g[29], g[30], g[32] = f[14], f[15], f[15], f[18], f[23], str(int(f[24]) + int(f[28])), f[26]
                f = g
            rows.append(dict(condition=name, samples=len(samples), mean_w=round(st.mean(samples), 4), sd_w=round(st.pstdev(samples), 4),
                             p10_w=round(sorted(samples)[len(samples) // 10], 3), p90_w=round(sorted(samples)[9 * len(samples) // 10], 3),
                             e2e_p50=f[21] if f else "", e2e_p99=f[22] if f else "", lat_p99=f[25] if f else "",
                             cpu_per_frame_us=f[27] if f else "", checked=f[29] if f else "", mismatches=f[30] if f else "",
                             avg_mismatches=f[32] if f else "", rc=prc))
            log.append("== %s (rc %d): %d samples, mean %.4f W\n%s%s" % (name, prc, len(samples), rows[-1]["mean_w"],
                                                                       "\n".join(l for l in o.splitlines() if not l.startswith(("S ", "T "))),
                                                                       ("\n[stderr] " + e) if e.strip() else ""))
            print(log[-1], flush=True)
    finally:
        cli.close()
    (ROOT / "results" / "overnight").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "overnight" / (out_name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "results" / "logs" / (out_name + ".log")).write_text("date %s\n%s\n" % (dt.datetime.now().isoformat(timespec="seconds"),
                                                                                  "\n".join(log)), encoding="utf-8")
    return 1 if any(r["rc"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
