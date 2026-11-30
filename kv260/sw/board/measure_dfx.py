"""L2 on the KV260: time partial reconfiguration with AMD's prebuilt two-slot DFX example (k26-dfx-2rp).

We build no partial bitstreams of our own (Basic license; brief: do not work around licenses). AMD's example gives
measured partial-load times on this board for reconfigurable partitions of known size, which replaces the analytic
L2 range of Phase 6.

Steps (all timed on the board with date +%s%N around each command, so SSH time is excluded):
  0. the firmware of package xlnx-firmware-k26-dfx-2rp 0.12-0xlnx2 (apt-get download, dpkg-deb -x into
     ~/spikgru/dfx/x) is copied to /lib/firmware/xilinx/k26-dfx-2rp, which is what installing the package does (the
     automatic updater held the dpkg lock). dfx-mgrd is stopped while the folder changes: on 2026-11-29 it crashed
     (SIGSEGV) when a load request arrived while it was still rescanning after a copy.
  1. xmutil unloadapp, xmutil loadapp k26-dfx-2rp (static shell, full bitstream)
  2. reps x: xmutil loadapp AES128 (slot 0), xmutil loadapp FFT (slot 1), check both with xmutil listapps,
     xmutil unloadapp 1, xmutil unloadapp 0
  3. reps x the same with dfx-mgr-client -load / -remove (no Python wrapper)
  4. reps x: fpgautil -b <slot-0 partial> -f Partial with slot 0 unloaded: partial load without dfx-mgr
  5. clean-up: unload, stop dfx-mgrd, remove the folder, start dfx-mgrd, xmutil loadapp <--restore>, bit-exact verify
A run counts only if dfx-mgrd stayed up and every listapps check shows AES128 in slot 0 and FFT in slot 1.
Outputs: results/board_dfx_reload.csv (cmd, arg, rc, us), results/logs/board_dfx_reload.log. Label [board].

usage: KRIA_PW=... python sw/board/measure_dfx.py [--reps 10] [--restore spikgru] [--max-load 0.5]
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

SRC = "/home/ubuntu/spikgru/dfx/x/lib/firmware/xilinx/k26-dfx-2rp"
DST = "/lib/firmware/xilinx/k26-dfx-2rp"
P0 = DST + "/AES128/AES128_slot0/opendfx_shell_i_RP_0_AES128_inst_0_partial.bin"
HOST = "/home/ubuntu/spikgru/host"

PREP = r"""
set -e
test -d %(src)s
test ! -e %(dst)s
systemctl stop dfx-mgr
cp -r %(src)s %(dst)s
systemctl start dfx-mgr
sleep 15
systemctl is-active dfx-mgr
stat -c '%%s %%n' %(dst)s/opendfx_shell_wrapper.bin %(dst)s/AES128/*/*partial.bin %(dst)s/FFT/*/*partial.bin
xmutil listapps
"""

TIMED = r"""
t() { local a b; a=$(date +%%s%%N); "$@" > /tmp/dfx_cmd.out 2>&1; local rc=$?; b=$(date +%%s%%N); echo "T $1 $2 $3 rc=$rc us=$(( (b - a) / 1000 ))"; }
slots() { xmutil listapps 2>&1 | awk '$1=="AES128"||$1=="FFT"{s=$NF; sub(",","",s); printf "%%s=%%s ", $1, s}'; }
up() { systemctl is-active --quiet dfx-mgr || { echo "ABORT dfx-mgrd is not running"; exit 3; }; }
t xmutil unloadapp
t xmutil loadapp k26-dfx-2rp
cat /tmp/dfx_cmd.out
up
echo "S base $(slots)"
for i in $(seq 1 %(reps)d); do
  t xmutil loadapp AES128
  t xmutil loadapp FFT
  up; echo "S xmutil $i $(slots)"
  t xmutil unloadapp 1
  t xmutil unloadapp 0
  up
done
for i in $(seq 1 %(reps)d); do
  t dfx-mgr-client -load AES128
  t dfx-mgr-client -load FFT
  up; echo "S client $i $(slots)"
  t dfx-mgr-client -remove 1
  t dfx-mgr-client -remove 0
  up
done
for i in $(seq 1 %(reps)d); do
  t fpgautil -b %(p0)s -f Partial
done
cat /tmp/dfx_cmd.out
up
echo "S end $(slots)"
"""

CLEAN = r"""
xmutil unloadapp 1 > /dev/null 2>&1
xmutil unloadapp 0 > /dev/null 2>&1
xmutil unloadapp > /dev/null 2>&1
systemctl stop dfx-mgr
rm -rf %(dst)s
systemctl start dfx-mgr
sleep 15
xmutil unloadapp
xmutil loadapp %(restore)s
xmutil listapps
cat /sys/class/fpga_manager/fpga0/state
cd %(host)s && ./spikgru_host verify 0xA0000000 golden h16d8relu_w12h12 | tail -1
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--restore", default="spikgru")
    ap.add_argument("--max-load", type=float, default=0.5)
    a = ap.parse_args()
    cli = remote.connect()
    out = err = clean = ""
    try:
        state = remote.run(cli, "cat /proc/loadavg; echo apt_running $(pgrep -c -f 'unattended-upgrade|apt-get|dpkg'); "
                                "dpkg-query -W dfx-mgr xrt", echo=False)[1]
        load = float(state.split()[0])
        if load > a.max_load:
            raise SystemExit("board is busy (load %.2f); not timing" % load)
        rc, prep, e = remote.run(cli, PREP % dict(src=SRC, dst=DST), sudo=True, timeout=300, echo=False)
        if rc != 0:
            clean = remote.run(cli, CLEAN % dict(dst=DST, restore=a.restore, host=HOST), sudo=True, timeout=600, echo=False)[1]
            raise SystemExit("preparation failed (rc %d): %s %s\nclean-up: %s" % (rc, prep, e, clean))
        try:
            rc_t, out, err = remote.run(cli, TIMED % dict(reps=a.reps, p0=P0), sudo=True, timeout=3600, echo=False)
        finally:
            clean = remote.run(cli, CLEAN % dict(dst=DST, restore=a.restore, host=HOST), sudo=True, timeout=600, echo=False)[1]
    finally:
        cli.close()
    rows, checks = [], []
    for line in out.splitlines():
        if line.startswith("T ") and " rc=" in line:
            f = line.split()
            rows.append(dict(cmd=f[1], arg=" ".join(f[2:-2]), rc=int(f[-2][3:]), us=int(f[-1][3:])))
        elif line.startswith("S xmutil") or line.startswith("S client"):
            checks.append(line)
    good = [c for c in checks if "AES128=0" in c and "FFT=1" in c]
    valid = rc_t == 0 and "ABORT" not in out and len(checks) == 2 * a.reps and len(good) == len(checks)
    with open(ROOT / "results" / "board_dfx_reload.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cmd", "arg", "rc", "us"])
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault("%s %s" % (r["cmd"], r["arg"]), []).append(r["us"] / 1e3)
    summ = ["%-40s n=%-3d median %7.1f ms  min %7.1f  max %7.1f" % (k[:40], len(v), stats.median(v), min(v), max(v))
            for k, v in groups.items()]
    bad = [r for r in rows if r["rc"] != 0]
    text = ("date %s\nboard state before: %s\nprepare:\n%s\nper command:\n%s\nfailed commands: %d\n"
            "slot checks: %d of %d show AES128 in slot 0 and FFT in slot 1\nRUN VALID: %s\n\nraw:\n%s\n[stderr] %s\n"
            "clean-up:\n%s\n" % (dt.datetime.now().isoformat(timespec="seconds"), state.strip(), prep.strip(), "\n".join(summ),
                                 len(bad), len(good), len(checks), valid, out.strip(), err.strip(), clean.strip()))
    (ROOT / "results" / "logs" / "board_dfx_reload.log").write_text(text, encoding="utf-8")
    print(text)
    return 0 if valid and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
