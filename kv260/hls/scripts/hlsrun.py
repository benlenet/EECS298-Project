"""Run Vitis HLS steps, hiding the CLI differences between releases.

New CLI (2024.x+):  v++ -c --mode hls            -> synthesis
                    vitis-run --mode hls --csim|--cosim|--impl|--package
Legacy CLI:         vitis_hls -f script.tcl

Sources are copied into a space-free build directory first: the AMD tools do
not cope with spaces in paths, and the repository lives under OneDrive.

usage: python hlsrun.py --top NAME --src a.cpp b.h --tb tb.cpp --steps csim synth cosim impl
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOTS = ["C:/AMDDesignTools", "C:/Xilinx", "C:/AMD", "/tools/Xilinx", "/opt/Xilinx",
         str(Path.home() / "Xilinx")]
DEFAULT_BUILD = Path(os.environ.get("SPIKGRU_BUILD", str(Path.home() / "spikgru-work" / "build")))
STEP_ORDER = ["csim", "synth", "cosim", "package", "impl"]


def find_tools():
    """Return (version, settings scripts, style) for the newest install found."""
    found = []
    for root in ROOTS:
        p = Path(root)
        if not p.is_dir():
            continue
        for v in p.iterdir():
            if not re.fullmatch(r"\d{4}\.\d", v.name):
                continue
            ext = "bat" if os.name == "nt" else "sh"
            s = [v / t / f"settings64.{ext}" for t in ("Vitis", "Vivado", "Vitis_HLS")]
            s = [x for x in s if x.exists()]
            if not s:
                continue
            exe = "vitis-run.bat" if os.name == "nt" else "vitis-run"
            new = (v / "Vitis" / "bin" / exe).exists()
            found.append((v.name, s, "new" if new else "legacy"))
    if not found:
        raise SystemExit("no Vitis HLS install found")
    return sorted(found)[-1]


def run_env(cmd, cwd, log, timeout, settings):
    """Run cmd with the AMD settings sourced; return (rc, seconds)."""
    t0 = time.time()
    if os.name == "nt":
        # A generated batch file avoids cmd.exe quoting problems around `call`.
        bat = Path(cwd) / "_run_step.bat"
        lines = ["@echo off"]
        lines += ['call "%s" >nul 2>&1' % s for s in settings]
        lines += ["call " + subprocess.list2cmdline([str(c) for c in cmd]), "exit /b %ERRORLEVEL%"]
        bat.write_text("\n".join(lines) + "\n")
        full = ["cmd", "/c", str(bat)]
    else:
        src = " && ".join("source %s" % s for s in settings)
        full = ["bash", "-c", src + " && " + " ".join(map(str, cmd))]
    env = os.environ.copy()
    if os.name == "nt":
        # Drop Git-for-Windows / MSYS folders from PATH: their libstdc++-6.dll shadows the one the co-sim programs
        # are built for (seen as 0xC0000139 "entry point not found" and "C/RTL co-simulation file generation failed").
        keep = [d for d in env.get("PATH", "").split(os.pathsep)
                if not any(s in d.lower() for s in ("\\git\\", "/git/", "msys", "\\ucrt64", "\\mingw64"))]
        env["PATH"] = os.pathsep.join(keep)
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(full, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
            rc = -9
    return rc, time.time() - t0


def is_src(f):
    return Path(f).suffix in (".cpp", ".c", ".cc")


def write_cfg(path, a, work):
    lines = ["part=%s" % a.part, "", "[hls]", "clock=%sns" % a.clock_ns, "syn.top=%s" % a.top,
             "flow_target=vivado"]
    if a.uncertainty:
        lines.append("clock_uncertainty=%s" % a.uncertainty)
    cf = " ".join(["-I" + work.as_posix()] + a.cflags)
    for s in a.src:
        if is_src(s):
            n = Path(s).name
            lines += ["syn.file=%s" % n, "syn.file_cflags=%s,%s" % (n, cf)]
    for t in a.tb:
        n = Path(t).name
        lines.append("tb.file=%s" % n)
        if is_src(t):
            lines.append("tb.file_cflags=%s,%s" % (n, cf))
    if a.ldflags:
        lines.append("csim.ldflags=%s" % a.ldflags)
    lines += a.extra
    path.write_text("\n".join(lines) + "\n")


def write_legacy_tcl(path, a):
    cf = " ".join(["-I."] + a.cflags)
    L = ["open_project -reset proj", "set_top %s" % a.top]
    L += ['add_files %s -cflags "%s"' % (Path(s).name, cf) for s in a.src if is_src(s)]
    L += ['add_files -tb %s -cflags "%s"' % (Path(t).name, cf) for t in a.tb]
    L += ["open_solution -reset sol1", "set_part %s" % a.part, "create_clock -period %s" % a.clock_ns]
    tcl = {"csim": "csim_design", "synth": "csynth_design", "cosim": "cosim_design",
           "package": "export_design", "impl": "export_design -flow impl"}
    L += [tcl[s] for s in STEP_ORDER if s in a.steps] + ["exit"]
    path.write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--top", required=True)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--tb", nargs="*", default=[])
    ap.add_argument("--part", default="xck26-sfvc784-2LV-c")
    ap.add_argument("--clock-ns", type=float, default=4.0)
    ap.add_argument("--uncertainty")
    ap.add_argument("--cflags", default="", help="compiler flags as one string, e.g. --cflags=\"-Idir -DX=1\"")
    ap.add_argument("--ldflags", default="")
    ap.add_argument("--extra", nargs="*", default=[], help="extra [hls] config lines")
    ap.add_argument("--steps", nargs="+", default=["csim", "synth"], choices=STEP_ORDER)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--build", default=str(DEFAULT_BUILD))
    a = ap.parse_args(argv)
    a.cflags = a.cflags.split()
    ver, settings, style = find_tools()
    work = Path(a.build) / (a.name or a.top)
    if " " in str(work):
        raise SystemExit("build directory must not contain spaces: %s" % work)
    work.mkdir(parents=True, exist_ok=True)
    for f in list(a.src) + list(a.tb):
        shutil.copy(f, work / Path(f).name)
    print("Vitis %s (%s CLI), work dir %s" % (ver, style, work), flush=True)
    if style == "legacy":
        write_legacy_tcl(work / "run.tcl", a)
        rc, s = run_env(["vitis_hls", "-f", "run.tcl"], work, work / "run.log", a.timeout, settings)
        print("legacy flow: rc=%d %.0fs" % (rc, s))
        return abs(rc)
    write_cfg(work / "hls_config.cfg", a, work)
    worst = 0
    for st in [s for s in STEP_ORDER if s in a.steps]:
        log = work / ("%s.log" % st)
        if st == "synth":
            cmd = ["v++", "-c", "--mode", "hls", "--config", "hls_config.cfg", "--work_dir", "comp"]
        else:
            cmd = ["vitis-run", "--mode", "hls", "--" + st, "--config", "hls_config.cfg", "--work_dir", "comp"]
        rc, s = run_env(cmd, work, log, a.timeout, settings)
        worst = max(worst, abs(rc))
        print("%s: rc=%d %.0fs log=%s" % (st, rc, s, log), flush=True)
        if rc != 0 and st in ("csim", "synth"):
            break
    return worst


if __name__ == "__main__":
    sys.exit(main())
