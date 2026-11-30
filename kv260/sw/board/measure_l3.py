"""L3 on the KV260: time a full PL reconfiguration (default: the stock k26-starter-kits bitstream; --app spikgru for ours).

Paths timed (on the board, with date +%s%N around each command, so SSH time is excluded):
  xmutil unloadapp / xmutil loadapp k26-starter-kits   (dfx-mgr: bitstream + device-tree overlay)
  fpgautil -b <bit.bin> -f Full                         (FPGA manager only, no overlay)
At the end the board is put back with `xmutil loadapp <--restore>` (default: the timed app).
The stock .bit.bin is 1.87 MB, which suggests a compressed bitstream; compressed size depends on the design,
so these times are for this bitstream. Our design's load time must be measured once its bitstream exists.

usage: python sw/board/measure_l3.py [--reps 10]   -> results/board_l3_reload.csv, results/logs/board_l3_reload.log
       python sw/board/measure_l3.py --app spikgru --bit /lib/firmware/xilinx/spikgru/spikgru.bit.bin --label spikgru
                                      -> results/board_l3_reload_spikgru.csv, results/logs/board_l3_reload_spikgru.log
"""
import argparse
import csv
import datetime as dt
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

APP = "k26-starter-kits"
BIT = "/lib/firmware/xilinx/k26-starter-kits/k26_starter_kits.bit.bin"

TIMED = r"""
t() { local a b; a=$(date +%%s%%N); "$@" > /tmp/l3_cmd.out 2>&1; local rc=$?; b=$(date +%%s%%N); echo "$1 rc=$rc us=$(( (b - a) / 1000 ))"; }
for i in $(seq 1 %(reps)d); do
  t xmutil unloadapp
  t xmutil loadapp %(app)s
done
xmutil unloadapp > /dev/null 2>&1
for i in $(seq 1 %(reps)d); do
  t fpgautil -b %(bit)s -f Full
done
xmutil loadapp %(restore)s > /dev/null 2>&1
xmutil listapps 2>&1 | grep -c %(restore)s
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--app", default=APP)
    ap.add_argument("--bit", default=BIT)
    ap.add_argument("--restore", default=None, help="app to leave loaded (default: --app)")
    ap.add_argument("--label", default="", help="suffix for the output files")
    ap.add_argument("--max-load", type=float, default=0.5)
    a = ap.parse_args()
    restore = a.restore or a.app
    sfx = ("_" + a.label) if a.label else ""
    cli = remote.connect()
    try:
        load = float(remote.run(cli, "cut -d' ' -f1 /proc/loadavg", echo=False)[1])
        if load > a.max_load:
            raise SystemExit("board is busy (load %.2f); not timing" % load)
        info = remote.run(cli, "stat -c '%%s %%n' %s /lib/firmware/xilinx/%s/*.dtbo; xmutil listapps | tail -n +2; "
                               "cat /sys/class/fpga_manager/fpga0/state; cat /proc/loadavg; echo apt_running $(pgrep -c -f 'unattended-upgrade|apt-get|dpkg')"
                               % (a.bit, a.app), sudo=True, echo=False)[1]
        rc, out, err = remote.run(cli, TIMED % dict(reps=a.reps, app=a.app, bit=a.bit, restore=restore), sudo=True, timeout=1800, echo=False)
        after = remote.run(cli, "xmutil listapps | tail -n +2; cat /sys/class/fpga_manager/fpga0/state; "
                                "dmesg | grep -i -E 'fpga|zynqmp' | tail -5", sudo=True, echo=False)[1]
    finally:
        cli.close()
    rows = []
    for line in out.splitlines():
        if " rc=" in line and " us=" in line:
            cmd, rcs, us = line.split()
            rows.append(dict(cmd=cmd, rc=int(rcs[3:]), us=int(us[3:])))
    path = ROOT / "results" / ("board_l3_reload%s.csv" % sfx)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cmd", "rc", "us"])
        w.writeheader()
        w.writerows(rows)
    summ, groups, seq = [], {}, rows
    # rows alternate unloadapp/loadapp for xmutil, then fpgautil
    xm = [r for r in seq if r["cmd"] == "xmutil"]
    groups["xmutil unloadapp"] = [r["us"] / 1e3 for r in xm[0::2]]
    groups["xmutil loadapp"] = [r["us"] / 1e3 for r in xm[1::2]]
    groups["fpgautil -b (Full)"] = [r["us"] / 1e3 for r in seq if r["cmd"] == "fpgautil"]
    for k, v in groups.items():
        if v:
            summ.append("%-20s n=%d  median %.1f ms  min %.1f  max %.1f" % (k, len(v), stats.median(v), min(v), max(v)))
    bad = [r for r in rows if r["rc"] != 0]
    text = ("date %s\nbefore:\n%s\n%s\nfailed commands: %d\nafter:\n%s\n[stderr]\n%s\n" %
            (dt.datetime.now().isoformat(timespec="seconds"), info.strip(), "\n".join(summ), len(bad), after.strip(), err.strip()))
    (ROOT / "results" / "logs" / ("board_l3_reload%s.log" % sfx)).write_text(text, encoding="utf-8")
    print(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
