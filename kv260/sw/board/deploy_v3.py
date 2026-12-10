"""Install a kernel v3 bitstream into the sagru app folder on the KV260 (overnight run O2), or restore the previous
known-good app folder. Only /lib/firmware/xilinx/sagru and its one-time backup copy are touched.

  install:  KRIA_PW=... python sw/board/deploy_v3.py --bit C:/.../sagru.bit.bin [--mhz 250]
     1. u-dma-buf as in deploy.py (must already work)
     2. once: copy the app folder to /lib/firmware/xilinx/sagru_known_good_<date> (dfx-mgr stopped meanwhile: the
        daemon watches /lib/firmware/xilinx and has crashed before when a folder changed under it)
     3. unload the app; with dfx-mgr stopped, replace sagru.bit.bin and sagru.dtbo (hw/overlay/sagru_v3.dtso
        compiled on the board; --mhz rewrites the PL clock rate in the overlay); start dfx-mgr
     The app is ALWAYS unloaded with `xmutil unloadapp` before dfx-mgr is stopped. A daemon that is stopped while
     an app is loaded leaves the app's device-tree overlay applied; the restarted daemon does not know it, every
     later load fails with "Region already has overlay applied" in the kernel log while xmutil still prints
     "loaded to slot 0", and the old bitstream keeps running (this happened on the first v3 install, 2026-11-30;
     recovered with a plain `xmutil unloadapp; xmutil loadapp sagru`). The load step therefore also checks that
     the new design is really in the PL: the sagru-irq UIO device exists and the kernel's frame counter restarted.
     4. modprobe uio_pdrv_genirq of_id=generic-uio (not persistent) for the completion interrupt
     5. xmutil loadapp sagru; PL clock; the UIO device; the v2 host program (unchanged) must verify every earlier
        golden tag bit-exactly on the new bitstream (the v3 register map is a superset of v2's)
  restore:  KRIA_PW=... python sw/board/deploy_v3.py --restore
     puts the backup copy back as the app folder, loads it and verifies the deployed golden tag.
  Equivalent on the board itself (one line):
     sudo sh -c 'xmutil unloadapp; systemctl stop dfx-mgr; rm -rf /lib/firmware/xilinx/sagru; cp -a /lib/firmware/xilinx/sagru_known_good_<date> /lib/firmware/xilinx/sagru; systemctl start dfx-mgr; sleep 15; xmutil loadapp sagru'
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402
from deploy import APP, HOST, UDMABUF, step  # noqa: E402

BACKUP = "/lib/firmware/xilinx/sagru_known_good_20261130"
TAGS = ["h16d8relu_w12h12", "h16d8relu_w12h12_n1", "h16d8relu_w12h12_n1d4", "h16d8relu_w12h12_e6"]

BACKUP_CMD = r"""
if [ -d %(b)s ]; then echo "backup exists"; else
  xmutil unloadapp > /dev/null 2>&1 || true
  systemctl stop dfx-mgr; cp -a %(app)s %(b)s; systemctl start dfx-mgr; sleep 15; echo "backup made"
fi
ls -la %(b)s; md5sum %(b)s/sagru.bit.bin; systemctl is-active dfx-mgr
""" % dict(app=APP, b=BACKUP)

INSTALL = r"""
set -e
cd %(host)s
sed 's/assigned-clock-rates = <[0-9]*>/assigned-clock-rates = <%(hz)d>/' sagru_v3.dtso > sagru_v3_inst.dtso
dtc -@ -I dts -O dtb -o sagru_v3.dtbo sagru_v3_inst.dtso 2>&1 | grep -v Warning || true
test -s sagru_v3.dtbo
xmutil unloadapp > /dev/null 2>&1 || true
systemctl stop dfx-mgr
cp %(app)s/sagru.bit.bin %(host)s/sagru_prev.bit.bin
cp sagru_new.bit.bin %(app)s/sagru.bit.bin
cp sagru_v3.dtbo %(app)s/sagru.dtbo
systemctl start dfx-mgr
sleep 15
systemctl is-active dfx-mgr
md5sum %(app)s/sagru.bit.bin %(app)s/sagru.dtbo
"""

RESTORE = r"""
set -e
test -d %(b)s
xmutil unloadapp > /dev/null 2>&1 || true
systemctl stop dfx-mgr
rm -rf %(app)s
cp -a %(b)s %(app)s
systemctl start dfx-mgr
sleep 15
systemctl is-active dfx-mgr
md5sum %(app)s/sagru.bit.bin
""" % dict(app=APP, b=BACKUP)

LOAD = r"""
if [ ! -d /sys/module/uio_pdrv_genirq ]; then modprobe uio_pdrv_genirq of_id=generic-uio; fi
xmutil unloadapp > /dev/null 2>&1 || true      # the restarted daemon loads the default app; remove it first
sleep 1
ls /sys/kernel/config/device-tree/overlays/ | sed 's/^/overlay still applied before the load: /'
xmutil loadapp sagru; sleep 2
xmutil listapps | grep sagru
grep ' pl0_ref ' /sys/kernel/debug/clk/clk_summary
for u in /sys/class/uio/uio*; do [ -e $u/name ] && echo "$u $(cat $u/name)"; done
grep -i sagru /proc/interrupts || true
dmesg | tail -6
"""


def verify(cli, tags, fresh=False):
    """Every tag must pass. With fresh, the first run must also show a restarted frame counter (the verify mode
    runs 900 frame calls; a design that was already loaded has counted far more): proof that the PL was reconfigured."""
    import re
    ok = True
    for i, t in enumerate(tags):
        rc, o = step(cli, "verify " + t, "cd %s && ./sagru_host verify 0xA0000000 golden %s | tail -3" % (HOST, t))
        ok = ok and "BOARD RESULT PASS" in o
        if fresh and i == 0:
            m = re.search(r"status register (\d+)", o)
            if not m or int(m.group(1)) > 2000:
                print("frame counter did not restart (%s): the PL was not reconfigured" % (m.group(1) if m else "?"))
                ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit")
    ap.add_argument("--mhz", type=float, default=250.0)
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--build-id", default="", help="expected build ID (hex) of a bitstream built with SG_BUILD_ID; the deploy "
                    "fails if the loaded design reports another one. Omit for bitstreams without the register.")
    a = ap.parse_args()
    if a.bit and "DO_NOT_LOAD" in Path(a.bit).name:
        # e.g. G3 attempt 1 (2026-11-30): its reset is held for ever and the first register access froze the board
        raise SystemExit("refusing to install %s: the file is marked DO_NOT_LOAD" % a.bit)
    cli = remote.connect()
    try:
        if step(cli, "u-dma-buf", UDMABUF)[0] != 0:
            raise SystemExit("u-dma-buf not available")
        if a.restore:
            if step(cli, "restore", RESTORE)[0] != 0:
                raise SystemExit("restore failed")
            step(cli, "load", "xmutil unloadapp > /dev/null 2>&1; sleep 1; xmutil loadapp sagru; sleep 2; xmutil listapps | grep sagru; "
                              "grep ' pl0_ref ' /sys/kernel/debug/clk/clk_summary; dmesg | tail -4")
            ok = verify(cli, TAGS[:1], fresh=True)
            print("RESTORE %s" % ("PASS" if ok else "FAIL"))
            return 0 if ok else 1
        if step(cli, "backup", BACKUP_CMD)[0] != 0:
            raise SystemExit("backup failed; nothing installed")
        remote.put(cli, a.bit, HOST + "/sagru_new.bit.bin")
        remote.put(cli, ROOT / "hw" / "overlay" / "sagru_v3.dtso", HOST + "/sagru_v3.dtso")
        if step(cli, "install", INSTALL % dict(app=APP, host=HOST, hz=int(round(a.mhz * 1e6))))[0] != 0:
            raise SystemExit("install failed")
        rc, o = step(cli, "load", LOAD)
        if "sagru-irq" not in o:
            print("the v3 design is NOT loaded (no sagru-irq UIO device); see the kernel log above")
            return 1
        if a.build_id:                                   # GPU run, section 3: the design that answers must be the one meant
            rc, o = step(cli, "build id", "cd %s && ./sagru_host2 maptime 0xA0000000 16 idcheck v3=1,id=%s 2>&1" % (HOST, a.build_id))
            if rc != 0 or ("build id 0x%08x ok" % int(a.build_id, 16)) not in o:
                print("DEPLOY V3 FAIL: the loaded design does not report build ID %s" % a.build_id)
                return 1
        else:
            print("no build-ID check (bitstream built before the register existed)")
        ok = verify(cli, TAGS, fresh=True)
        print("DEPLOY V3 %s" % ("PASS: every earlier golden tag is bit-exact on the new bitstream" if ok else "FAIL"))
        return 0 if ok else 1
    finally:
        cli.close()


if __name__ == "__main__":
    sys.exit(main())
