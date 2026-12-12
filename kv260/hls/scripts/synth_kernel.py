"""Vitis HLS run of the SA-GRU kernel: C-sim against the golden vectors, C-synthesis, optionally co-sim and
out-of-context implementation; parses the reports into one row of results/hls_sweep.csv.

usage: python hls/scripts/synth_kernel.py --name k1_c4_n4096 [--kernel top|axis] [--tag h16d8relu_w12h12]
           [--defines SG_C=4 SG_NMAX=4096] [--clock-ns 4] [--steps csim synth] [--h-active 16] [--frames 900]
Sources are staged in a space-free folder under sagru-work/build (the repository path has a space);
headers are found through -I, so generated/sg_config.h keeps its relative include.
Labels: csim [fixed-sim], synth numbers [HLS-est], impl numbers [post-impl].
"""
import argparse
import csv
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("SAGRU_BUILD", str(Path.home() / "sagru-work" / "build")))   # same default as hlsrun.py
TOPS = {"top": ("sagru_top.cpp", "sagru_top"), "axis": ("sagru_axis.cpp", "sagru_axis"),
        "lanes": ("sagru_lanes.cpp", "sagru_top")}


def stage(name, tag):
    st = BUILD / (name + "_stage")
    if st.exists():
        try:
            shutil.rmtree(st)
        except PermissionError:                 # Windows may briefly hold freshly written files (e.g. a scan)
            st = BUILD / (name + "_stage_" + dt.datetime.now().strftime("%H%M%S"))
    (st / "src" / "generated").mkdir(parents=True)
    for f in ("sagru_core.h", "sagru_kernel.h", "sagru_top.cpp", "sagru_axis.cpp", "sagru_lanes.cpp"):
        shutil.copy(ROOT / "hls" / "src" / f, st / "src" / f)
    shutil.copy(ROOT / "hls" / "src" / "generated" / ("banks_%s.h" % tag), st / "src" / "generated" / "sg_config.h")
    (st / "tb").mkdir()
    shutil.copy(ROOT / "hls" / "tb" / "tb_top.cpp", st / "tb" / "tb_top.cpp")
    shutil.copytree(ROOT / "ref" / "golden" / ("txt_%s" % tag), st / "golden")
    return st


def txt(e, path, default=""):
    x = e.find(path)
    return x.text.strip() if x is not None and x.text else default


def parse_synth(work, top):
    rep = work / "comp" / "hls" / "syn" / "report"
    r = ET.parse(rep / "csynth.xml").getroot()
    row = dict(est_clock_ns=txt(r, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
               target_ns=txt(r, "UserAssignments/TargetClockPeriod"))
    for k in ("BRAM_18K", "DSP", "FF", "LUT", "URAM"):
        row[k] = txt(r, "AreaEstimates/Resources/" + k)
    # loop II and depth from every per-function report (the frame loop is LOOP_NC)
    loops = []
    for f in rep.glob("*_csynth.xml"):
        fr = ET.parse(f).getroot()
        for e in fr.iter():
            if e.find("PipelineII") is not None and e.tag not in ("SummaryOfOverallLatency",):
                loops.append((e.tag, txt(e, "PipelineII"), txt(e, "PipelineDepth"), txt(e, "TripCount")))
    nc = [l for l in loops if "LOOP_NC" in l[0]]
    row["loop_nc_ii"] = nc[0][1] if nc else ""
    row["loop_nc_depth"] = nc[0][2] if nc else ""
    row["loops"] = "; ".join("%s II=%s depth=%s" % (n, ii, d) for n, ii, d, _ in sorted(set(loops)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kernel", choices=list(TOPS), default="top")
    ap.add_argument("--tag", default="h16d8relu_w12h12")
    ap.add_argument("--defines", nargs="*", default=["SG_C=4", "SG_NMAX=4096"])
    ap.add_argument("--clock-ns", type=float, default=4.0)
    ap.add_argument("--steps", nargs="+", default=["csim", "synth"])
    ap.add_argument("--h-active", default="")
    ap.add_argument("--frames", type=int, default=0, help="limit golden frames (co-sim); 0 = all")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--extra", nargs="*", default=[], help="extra [hls] config lines, e.g. package.output.format=ip_catalog")
    a = ap.parse_args()
    st = stage(a.name, a.tag)
    src, top = TOPS[a.kernel]
    defs = ["-D" + d for d in a.defines] + (["-DSG_AXIS"] if a.kernel == "axis" else [])
    cflags = ["-I" + (st / "src").as_posix()] + defs
    golden = (st / "golden").as_posix()
    golden = golden[2:] if re.match(r"^[A-Za-z]:/", golden) else golden      # no drive letter: the co-sim RTL testbench generator
    argv = "%s %s %s %s" % (golden, a.tag, a.h_active or "0", a.frames or "")
    extra = ["csim.argv=" + argv.strip(), "cosim.argv=" + argv.strip()] + a.extra
    work = BUILD / a.name
    if work.exists():
        shutil.rmtree(work)
    cmd = [sys.executable, str(ROOT / "hls" / "scripts" / "hlsrun.py"), "--name", a.name, "--top", top,
           "--src", str(st / "src" / src), "--tb", str(st / "tb" / "tb_top.cpp"), "--clock-ns", str(a.clock_ns),
           "--steps"] + a.steps + ["--timeout", str(a.timeout), "--cflags=" + " ".join(cflags), "--extra"] + extra
    t0 = dt.datetime.now()
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout + p.stderr)
    row = dict(date=t0.isoformat(timespec="seconds"), name=a.name, kernel=a.kernel, tag=a.tag, defines=" ".join(a.defines),
               clock_target_ns=a.clock_ns, steps=" ".join(a.steps))
    rcs = dict(re.findall(r"^(\w+): rc=(-?\d+)", p.stdout, re.M))
    if not rcs:
        raise SystemExit("hlsrun ran no step (see output above); no row written")
    row.update({"rc_" + k: v for k, v in rcs.items()})
    if "csim" in a.steps and (work / "csim.log").exists():
        log = (work / "csim.log").read_text(errors="replace")
        m = re.findall(r"output mismatches (\d+), state mismatches \(first 32 frames\) (\d+)", log)
        row["csim"] = "PASS" if "RESULT PASS" in log else "FAIL"
        row["csim_mismatches"] = sum(int(x) + int(y) for x, y in m) if m else ""
    if "synth" in a.steps and rcs.get("synth") == "0":
        row.update(parse_synth(work, top))
    out = ROOT / "results" / "hls_sweep.csv"
    fields = ["date", "name", "kernel", "tag", "defines", "clock_target_ns", "steps", "rc_csim", "rc_synth", "rc_cosim", "rc_impl",
              "csim", "csim_mismatches", "est_clock_ns", "target_ns", "loop_nc_ii", "loop_nc_depth", "BRAM_18K", "DSP", "FF", "LUT",
              "URAM", "loops"]
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print({k: row.get(k, "") for k in fields if k != "loops"})
    return 0 if all(v == "0" for v in rcs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
