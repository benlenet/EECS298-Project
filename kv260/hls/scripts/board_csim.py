"""Bit-exact C-sim of the HLS kernel on the KV260's Arm cores (g++ on Linux), against ref/golden.

Why on the board: Smart App Control on the development laptop refuses locally built programs
(see env/TOOLCHAIN_REPORT.md). This is a plain g++ build of the HLS C++ with AMD's open-source
ap_int headers, the same check a Vitis C-sim does; results are labeled [fixed-sim], not [board].

usage: python hls/scripts/board_csim.py --kernel top|axis|rom --tag h16d8relu_w12h12 [--defines SG_C=4 SG_NMAX=64] [--name k1]
  top:  hls/src/sagru_top.cpp (m_axi; core in sagru_kernel.h) with hls/tb/tb_top.cpp
  axis: hls/src/sagru_axis.cpp (AXI4-Stream; same core) with hls/tb/tb_top.cpp built with -DSG_AXIS. Needs AMD's
        hls_stream.h, ap_axi_sdata.h and etc/hls_stream_common.h from the local Vitis install; they are copied only
        into the temporary build folder on the board (AMD proprietary: never into the repository).
  rom: hls/src/sagru_rom.cpp (banks compiled in) with hls/tb/tb_sagru.cpp
Writes results/logs/csim_<name>.log and appends a row to results/csim_runs.csv.
"""
import argparse
import csv
import datetime as dt
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
import remote  # noqa: E402

# AMD's open-source ap_int headers (github.com/Xilinx/HLS_arbitrary_Precision_Types); set SAGRU_AP_INC on other machines.
AP_INC = Path(os.environ.get("SAGRU_AP_INC", r"C:\Users\areeb\sagru-work\external\HLS_arbitrary_Precision_Types\include"))
REMOTE_BASE = "sagru/csim"
KERNELS = {"top": ("tb_top.cpp", "sagru_top.cpp"), "axis": ("tb_top.cpp", "sagru_axis.cpp"), "lanes": ("tb_top.cpp", "sagru_lanes.cpp"),
           "rom": ("tb_sagru.cpp", "sagru_rom.cpp")}
VITIS_INC = Path("C:/AMDDesignTools/2026.2/Vitis/include")
STREAM_HEADERS = ("hls_stream.h", "ap_axi_sdata.h", "etc/hls_stream_common.h")


def stage(tag, dst):
    """Copy everything the build needs into dst, keeping the include layout."""
    (dst / "src" / "generated").mkdir(parents=True)
    for f in ("sagru_core.h", "sagru_kernel.h", "sagru_top.cpp", "sagru_axis.cpp", "sagru_rom.cpp", "sagru_lanes.cpp"):
        shutil.copy(ROOT / "hls" / "src" / f, dst / "src" / f)
    gen = ROOT / "hls" / "src" / "generated"
    bank_h = gen / ("banks_%s.h" % tag)
    if not bank_h.exists():
        raise SystemExit("missing %s (run ref/export_golden.py)" % bank_h)
    shutil.copy(bank_h, dst / "src" / "generated" / "sg_config.h")      # the build reads sg_config.h
    (dst / "tb").mkdir()
    for f in ("tb_sagru.cpp", "tb_top.cpp"):
        shutil.copy(ROOT / "hls" / "tb" / f, dst / "tb" / f)
    shutil.copytree(AP_INC, dst / "ap_include")
    for h in STREAM_HEADERS:                    # AMD headers for the stream variant, build folder only
        (dst / "ap_include" / h).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(VITIS_INC / h, dst / "ap_include" / h)
    shutil.copytree(ROOT / "ref" / "golden" / ("txt_%s" % tag), dst / "golden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=["top", "axis", "rom", "lanes"], default="top")
    ap.add_argument("--tag", default="h16d8relu_w12h12")
    ap.add_argument("--name", default=None)
    ap.add_argument("--defines", nargs="*", default=[])
    ap.add_argument("--opt", default="-O2")
    ap.add_argument("--h-active", default="", help="top kernel: comma-separated h_active values to run, e.g. 16,32 (K2)")
    ap.add_argument("--local", action="store_true", help="build and run on this machine with the MinGW g++ of the AMD install")
    a = ap.parse_args()
    name = a.name or a.tag
    rdir = "%s/%s" % (REMOTE_BASE, name)
    defs = " ".join("-D" + d for d in a.defines + (["SG_AXIS"] if a.kernel == "axis" else []))
    tb, src = KERNELS[a.kernel]
    with tempfile.TemporaryDirectory() as td:
        st = Path(td) / "stage"
        stage(a.tag, st)
        if a.local:
            n, info, build, ob, rc_b, orun, rc_r = run_local(a, st, defs, tb, src)
            return finish(a, name, n, info, build, ob, rc_b, orun, rc_r)
        cli = remote.connect()
        try:
            remote.run(cli, "rm -rf ~/%s && mkdir -p ~/%s" % (rdir, rdir), echo=False)
            n = remote.put(cli, st, "/home/ubuntu/" + rdir)
            build = ("cd ~/%s && g++ -std=c++14 %s -Wno-unknown-pragmas %s -Iap_include -Isrc "
                     "tb/%s src/%s -o tb_sagru" % (rdir, a.opt, defs, tb, src))
            rc_b, ob, eb = remote.run(cli, build + " 2>&1", timeout=3600, echo=False)    # an H=32 build takes over 15 min on the A53
            if rc_b == 0:
                rc_r, orun, erun = remote.run(cli, "cd ~/%s && /usr/bin/time -f 'wall %%e s, maxrss %%M kB' ./tb_sagru golden %s %s 2>&1"
                                              % (rdir, a.tag, a.h_active), timeout=3600, echo=False)
            else:
                rc_r, orun, erun = -1, "", ""
            info = remote.run(cli, "uname -srm; g++ --version | head -1", echo=False)[1]
        finally:
            cli.close()
    info = "KV260 (%s)" % info.strip().replace("\n", "; ")
    return finish(a, name, n, info, build, ob, rc_b, orun, rc_r)


GXX = r"C:\AMDDesignTools\2026.2\tps\mingw\10.0.0\win64.o\nt\bin\g++.exe"


def run_local(a, st, defs, tb, src):
    """Same build on the laptop (MinGW g++ shipped with the AMD tools; its libstdc++ first on PATH)."""
    import os
    import shlex
    import subprocess
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(GXX) + os.pathsep + env.get("PATH", "")
    cmd = [GXX, "-std=c++14", a.opt, "-Wno-unknown-pragmas"] + shlex.split(defs) + ["-Iap_include", "-Isrc", "tb/" + tb,
                                                                                  "src/" + src, "-o", "tb_sagru.exe"]
    b = subprocess.run(cmd, cwd=st, capture_output=True, text=True, env=env)
    orun, rc_r = "", -1
    if b.returncode == 0:
        t0 = dt.datetime.now()
        r = subprocess.run([str(st / "tb_sagru.exe"), "golden", a.tag, a.h_active], cwd=st, capture_output=True, text=True, env=env)
        orun, rc_r = r.stdout + r.stderr + "wall %.1f s\n" % (dt.datetime.now() - t0).total_seconds(), r.returncode
    ver = subprocess.run([GXX, "--version"], capture_output=True, text=True, env=env).stdout.splitlines()[0]
    n = sum(1 for _ in st.rglob("*") if _.is_file())
    return n, "laptop (%s)" % ver, " ".join(cmd[1:]), b.stdout + b.stderr, b.returncode, orun, rc_r


def finish(a, name, n, info, build, ob, rc_b, orun, rc_r):
    log = ROOT / "results" / "logs" / ("csim_%s.log" % name)
    now = dt.datetime.now().isoformat(timespec="seconds")
    text = ("date %s\nhost %s\nfiles copied %d\n$ %s\n%s\nbuild rc %d\n$ ./tb_sagru golden %s\n%s\nrun rc %d\n"
            % (now, info.strip().replace("\n", "; "), n, build, ob, rc_b, a.tag, orun, rc_r))
    log.write_text(text, encoding="utf-8")
    m = re.findall(r"output mismatches (\d+), state mismatches \(first 32 frames\) (\d+)", orun)    # one line per h_active
    verdict = "PASS" if "RESULT PASS" in orun and rc_r == 0 else "FAIL"
    row = dict(date=now, name=name + ("_local" if a.local else ""), kernel=a.kernel, tag=a.tag, defines=" ".join(a.defines + (["h_active=" + a.h_active] if a.h_active else [])), opt=a.opt, build_rc=rc_b, run_rc=rc_r,
               y_mismatch=sum(int(v[0]) for v in m) if m else "", h_mismatch=sum(int(v[1]) for v in m) if m else "", verdict=verdict,
               log=log.relative_to(ROOT).as_posix())
    out = ROOT / "results" / "csim_runs.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(text)
    print("VERDICT", verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
