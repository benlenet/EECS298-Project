"""Bring the KV260 to a measurable state for the SA-GRU app (idempotent; run after a reboot or a new bitstream).

Steps, each skipped when already done:
  1. report: kernel, uptime, load, dpkg audit (read only), whether apt/unattended-upgrade is running
  2. u-dma-buf: build ~/sagru/udmabuf (v5.6.2 source already on the board) for the running kernel if the module
     is missing, and load it with one 1 MB buffer (udmabuf0=1048576); the host program sets sync_mode 2 itself
  3. leftovers: remove /lib/firmware/xilinx/k26-dfx-2rp (copied by measure_dfx.py) with dfx-mgrd stopped meanwhile
  4. --bit <local .bit.bin>: install it as /lib/firmware/xilinx/sagru/sagru.bit.bin (the previous one is kept as
     ~/sagru/host/sagru_prev.bit.bin), together with the 250 MHz overlay and shell.json already in that folder
  5. host program: copy sw/board/sagru_host.cpp to ~/sagru/host and build it (g++ -O2)
  6. xmutil unloadapp; xmutil loadapp sagru; PL clock; sagru_host verify (must print BOARD RESULT PASS)

usage: KRIA_PW=... python sw/board/deploy.py [--bit C:/.../sagru.bit.bin]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

HOST = "/home/ubuntu/sagru/host"
APP = "/lib/firmware/xilinx/sagru"

REPORT = r"""uname -r; uptime; echo apt_running $(pgrep -c -f 'unattended-upgrade|apt-get|dpkg'); dpkg --audit | head -5; echo audit_done"""

UDMABUF = r"""
set -e
if lsmod | grep -q '^u_dma_buf'; then echo "u-dma-buf already loaded"; ls -l /dev/udmabuf0; exit 0; fi
cd /home/ubuntu/sagru/udmabuf
K=$(uname -r)
if [ ! -f u-dma-buf.ko ] || ! modinfo -F vermagic ./u-dma-buf.ko | grep -q "^$K "; then
  make KERNEL_SRC=/lib/modules/$K/build clean > /dev/null 2>&1 || true
  make KERNEL_SRC=/lib/modules/$K/build all 2>&1 | tail -3      # the Makefile's own target sets CONFIG_U_DMA_BUF=m
fi
modinfo -F vermagic ./u-dma-buf.ko
insmod ./u-dma-buf.ko udmabuf0=1048576
sleep 1
ls -l /dev/udmabuf0; cat /sys/class/u-dma-buf/udmabuf0/phys_addr
"""

LEFTOVERS = r"""
if [ -e /lib/firmware/xilinx/k26-dfx-2rp ]; then
  systemctl stop dfx-mgr; rm -rf /lib/firmware/xilinx/k26-dfx-2rp; systemctl start dfx-mgr; sleep 15; echo "removed k26-dfx-2rp"
else echo "no DFX leftovers"; fi
systemctl is-active dfx-mgr
"""

LOAD = r"""
xmutil unloadapp > /dev/null 2>&1; xmutil loadapp sagru; sleep 1
xmutil listapps | grep sagru
grep ' pl0_ref ' /sys/kernel/debug/clk/clk_summary
md5sum %(app)s/sagru.bit.bin
cd %(host)s && ./sagru_host verify 0xA0000000 golden h16d8relu_w12h12
"""


def step(cli, name, cmd, sudo=True, timeout=1200):
    rc, o, e = remote.run(cli, cmd, sudo=sudo, timeout=timeout, echo=False)
    print("== %s (rc %d)\n%s%s" % (name, rc, o, ("[stderr] " + e) if e.strip() else ""), flush=True)
    return rc, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", help="local .bit.bin to install as the sagru app's bitstream")
    a = ap.parse_args()
    cli = remote.connect()
    try:
        step(cli, "report", REPORT)
        if step(cli, "u-dma-buf", UDMABUF)[0] != 0:
            raise SystemExit("u-dma-buf could not be built or loaded")
        step(cli, "leftovers", LEFTOVERS)
        if a.bit:
            remote.put(cli, a.bit, "/home/ubuntu/sagru/host/sagru_new.bit.bin")
            step(cli, "bitstream", "cp %s/sagru.bit.bin %s/sagru_prev.bit.bin && cp %s/sagru_new.bit.bin %s/sagru.bit.bin && "
                                   "md5sum %s/sagru.bit.bin %s/sagru_prev.bit.bin" % (APP, HOST, HOST, APP, APP, HOST))
        remote.put(cli, ROOT / "sw" / "board" / "sagru_host.cpp", HOST + "/sagru_host.cpp")
        if step(cli, "build host", "cd %s && g++ -O2 -std=c++17 -o sagru_host sagru_host.cpp -lpthread 2>&1 | tail -5; "
                                   "ls -l sagru_host" % HOST, sudo=False)[0] != 0:
            raise SystemExit("host program did not build")
        rc, o = step(cli, "load and verify", LOAD % dict(app=APP, host=HOST))
        if "BOARD RESULT PASS" not in o:
            raise SystemExit("verify did not pass")
    finally:
        cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
