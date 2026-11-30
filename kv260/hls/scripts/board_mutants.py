"""Mutation test for the kernel testbench: each mutant must FAIL the bit-exact C-sim on the board.
A surviving mutant means the golden vectors or the testbench cannot see that kind of bug.

Kernel under test: hls/src/spikgru_kernel.h + spikgru_core.h through spikgru_top.cpp, with hls/tb/tb_top.cpp.
usage: python hls/scripts/board_mutants.py [--tag h16d8relu_w12h12] [--jobs 3]
Writes results/csim_mutants.csv and results/logs/csim_mutants.log.
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw" / "board"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote  # noqa: E402
from board_csim import stage  # noqa: E402

# (name, file, old, new, what it models). Every occurrence of `old` is replaced.
MUTANTS = [
    # command layer (spikgru_top.cpp)
    ("bankmap_ignored", "src/spikgru_kernel.h", "bank = bank_map[n];", "bank = 0;", "per-neuron bank select lost (L0)"),
    ("bankmap_not_written", "src/spikgru_kernel.h", "bank_map[n] = nmap[n].range(1, 0);", "(void)nmap[n];", "SET_BANKMAP has no effect"),
    ("reset_ignored", "src/spikgru_kernel.h", "if (nmap[n][7]) h_mem[n] = 0;", "(void)nmap[n];", "RESET_STATE has no effect"),
    ("reset_wrong_bit", "src/spikgru_kernel.h", "if (nmap[n][7]) h_mem[n] = 0;", "if (nmap[n][0]) h_mem[n] = 0;", "RESET_STATE reads the wrong flag"),
    ("load_wrong_bank", "src/spikgru_kernel.h", "load_bank(payload, arg);", "load_bank(payload, 0);", "LOAD_BANK writes bank 0 (shadow bank overwrites live one)"),
    ("load_wh_bank0", "src/spikgru_kernel.h", "Wh_m[g][k * SG_H + j] = (sg::w_t)payload[p++];", "Wh_m[g][j] = (sg::w_t)payload[p++];", "W_hh of every bank loaded into bank 0's columns"),
    ("load_skips_bias", "src/spikgru_kernel.h", "    B_m[k][i] = (sg::b_t)payload[p++];", "    p++;", "LOAD_BANK drops the gate biases"),
    ("load_bo_missing", "src/spikgru_kernel.h", "BO_m[k] = (sg::b_t)payload[p];", "(void)p;", "LOAD_BANK drops the readout bias"),
    ("last_column_dropped", "src/spikgru_kernel.h", "if (col < SG_H) p +=", "if (col < SG_H - 1) p +=", "off-by-one in the column loop"),
    ("acc_not_reset", "src/spikgru_kernel.h", "(c == 0) ? (sg::acc_t)0 : acc[g]", "acc[g]", "running sum not cleared at a new neuron"),
    ("state_not_written", "src/spikgru_kernel.h", "h_mem[n] = pack(h_new);", "h_mem[n] = pack(h_cur);", "state write-back lost"),
    ("status_not_counted", "src/spikgru_kernel.h", "++frames_run;", "", "status register not updated"),
    # memory interface (spikgru_top.cpp: 128-bit words, burst reader and writer)
    ("y_padding_stale", "src/spikgru_top.cpp", "sg_word_t a = (l == 0) ? (sg_word_t)0 : acc;", "sg_word_t a = acc;", "y lanes past neuron n-1 carry stale data"),
    ("y_extra_word", "src/spikgru_top.cpp", "y[w] = ys.read();", "y[w] = ys.read();\n    if (w == (n_neurons + 7) / 8 - 1) y[w + 1] = 0;", "writer writes past ceil(n/8) words"),
    ("x_lane_swap", "src/spikgru_top.cpp", "(cur >> (16 * (n & 7)))", "(cur >> (16 * ((n & 7) ^ 1)))", "x lanes read in the wrong order"),
    # cell arithmetic (spikgru_core.h)
    ("round_ties_odd", "src/spikgru_core.h", "(rem == half && (f & 1) == 1)", "(rem == half && (f & 1) == 0)", "wrong tie rule in rounding"),
    ("round_truncate", "src/spikgru_core.h", "if (rem > half || (rem == half && (f & 1) == 1))", "if (false)", "truncation instead of rounding"),
    ("no_upper_saturation", "src/spikgru_core.h", "  if (q > hi) q = hi;\n  if (q < lo) q = lo;", "  if (q < lo) q = lo;", "signed upper saturation missing"),
    ("no_lower_saturation", "src/spikgru_core.h", "  if (q > hi) q = hi;\n  if (q < lo) q = lo;", "  if (q > hi) q = hi;", "signed lower saturation missing"),
    ("sigmoid_table_short", "src/spikgru_core.h", "if (idx > SG_NHALF - 1) idx = SG_NHALF - 1;\n  const ap_uint<SG_GW> v",
     "if (idx > SG_NHALF - 2) idx = SG_NHALF - 2;\n  const ap_uint<SG_GW> v", "sigmoid table clamp one entry short"),
    ("sigmoid_symmetry", "src/spikgru_core.h", "return (a < 0) ? (ap_uint<SG_GW>)(((ap_uint<SG_GW + 1>)1 << SG_GF) - v) : v;", "return v;", "sigma(-x) = 1 - sigma(x) lost"),
    ("tanh_odd_symmetry", "src/spikgru_core.h", "return (a < 0) ? (h_t)(-v) : v;", "return v;", "tanh(-x) = -tanh(x) lost"),
    ("update_mix", "src/spikgru_core.h", "(wide_t)z[i] * ((wide_t)h_old[i] - (wide_t)n)", "(wide_t)z[i] * ((wide_t)h_old[i])", "wrong h' = n + z(h - n)"),
    ("reset_gate_unused", "src/spikgru_core.h", "(((wide_t)r[i] * (wide_t)u) << SG_SH_RU)", "((((wide_t)1 << SG_GF) * (wide_t)u) << SG_SH_RU)", "r gate dropped"),
    ("readout_old_state", "src/spikgru_core.h", "o += (wide_t)wo[i] * (wide_t)h_new[i];", "o += (wide_t)wo[i] * (wide_t)h_old[i];", "readout from h instead of h'"),
    ("relu_missing", "src/spikgru_core.h", "(op > 0) ? (wide_t)((wide_t)op << SG_SH_OP) : (wide_t)0", "(wide_t)((wide_t)op << SG_SH_OP)", "relu dropped (negatives wrap in unsigned y)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="h16d8relu_w12h12")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--collect", action="store_true", help="only read the results of the last run on the board")
    ap.add_argument("--local", action="store_true", help="build and run on this machine (g++ from the AMD install)")
    a = ap.parse_args()
    if a.local:
        return run_local(a)
    rbase = "/home/ubuntu/spikgru/csim/mutants"
    if a.collect:
        cli = remote.connect()
        try:
            rc, out, err = remote.run(cli, COLLECT % dict(rb=rbase), echo=False)
        finally:
            cli.close()
        return report(a, out, err)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        stage(a.tag, base)
        cli = remote.connect()
        try:
            remote.run(cli, "rm -rf %s && mkdir -p %s" % (rbase, rbase), echo=False)
            remote.put(cli, base, rbase + "/base")
            for name, f, old, new, _ in MUTANTS:
                src = (base / f).read_text()
                if src.count(old) < 1:      # every occurrence is mutated (e.g. rounding in q_signed and q_unsigned)
                    raise SystemExit("mutant %s: pattern not found in %s" % (name, f))
                p = Path(td) / name / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(src.replace(old, new), newline="\n")
                remote.put(cli, p, "%s/%s/%s" % (rbase, name, f))
            script = r"""
set -u
cd %(rb)s
one() {
  m=$1; d=%(rb)s/w_$m; rm -rf $d; cp -r base $d; cp -r $m/* $d/
  cd $d
  if g++ -std=c++14 -O2 -Wno-unknown-pragmas -DSG_C=4 -DSG_NMAX=64 -Iap_include -Isrc tb/tb_top.cpp src/spikgru_top.cpp -o tb_bin 2> build.err; then
    ./tb_bin golden %(tag)s > run.out 2>&1; rc=$?; echo $rc > rc.txt
    echo "$m build_ok rc=$rc $(grep -h 'mismatches' run.out | head -1)"
  else
    echo "$m build_failed"
  fi
}
export -f one
ls -d */ | grep -v -e '^base/' -e '^w_' | tr -d / | xargs -P %(j)d -I{} bash -c 'one {}'
""" % dict(rb=rbase, tag=a.tag, j=a.jobs)
            rc, out, err = remote.run(cli, script, timeout=3600, echo=False)
        finally:
            cli.close()
    return report(a, out, err)


GXX = r"C:\AMDDesignTools\2026.2\tps\mingw\10.0.0\win64.o\nt\bin\g++.exe"


def run_local(a):
    """Same mutants, built with the MinGW g++ that ships with the AMD tools and run on this machine in parallel."""
    import concurrent.futures as cf
    import os
    import shutil
    import subprocess
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(GXX) + os.pathsep + env.get("PATH", "")      # the matching libstdc++ first

    def one(td, name, f, old, new):
        d = Path(td) / ("w_" + name)
        shutil.copytree(Path(td) / "base", d)
        src = (d / f).read_text()
        if src.count(old) < 1:
            return "%s missing_pattern" % name
        (d / f).write_text(src.replace(old, new), newline="\n")
        b = subprocess.run([GXX, "-std=c++14", "-O2", "-Wno-unknown-pragmas", "-DSG_C=4", "-DSG_NMAX=64", "-Iap_include", "-Isrc",
                            "tb/tb_top.cpp", "src/spikgru_top.cpp", "-o", "tb_bin.exe"], cwd=d, capture_output=True, text=True, env=env)
        if b.returncode:
            return "%s build_failed" % name
        r = subprocess.run([str(d / "tb_bin.exe"), "golden", a.tag], cwd=d, capture_output=True, text=True, env=env)
        line = next((l for l in r.stdout.splitlines() if "mismatches" in l), "")
        return "%s build_ok rc=%d %s" % (name, r.returncode, line)

    with tempfile.TemporaryDirectory() as td:
        stage(a.tag, Path(td) / "base")
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            lines = list(ex.map(lambda m: one(td, *m[:4]), MUTANTS))
    return report(a, "\n".join(lines), "")


# Results of a finished run, reconstructed from the files each mutant left (rc.txt, or RESULT lines in run.out).
COLLECT = r"""
cd %(rb)s
for d in w_*; do
  m=${d#w_}
  if [ ! -x $d/tb_bin ]; then echo "$m build_failed"; continue; fi
  if [ -f $d/rc.txt ]; then rc=$(cat $d/rc.txt)
  elif grep -q 'RESULT PASS' $d/run.out 2>/dev/null; then rc=0
  elif grep -q 'RESULT FAIL' $d/run.out 2>/dev/null; then rc=1
  else rc=unknown; fi
  echo "$m build_ok rc=$rc $(grep -h 'mismatches' $d/run.out 2>/dev/null | head -1)"
done
"""


def report(a, out, err):
    rows, lines = [], []
    by = {l.split()[0]: l for l in out.strip().splitlines() if l.strip()}
    for name, f, old, new, what in MUTANTS:
        l = by.get(name, name + " no_result")
        status = l.split()[1]
        rcv = l.split()[2][3:] if status == "build_ok" else ""
        if status != "build_ok" or rcv == "unknown":     # a mutant that does not build or run is an error, not a kill
            raise SystemExit("mutant %s did not build or run: %s (see build.err on the board)" % (name, l))
        killed = rcv != "0"                 # any failing exit (mismatch rc=1, or a crash) means the test caught it
        rows.append(dict(mutant=name, models=what, file=f, result=l.split(" ", 1)[1] if " " in l else l,
                         killed=int(killed)))
        lines.append("%-22s %-8s %s" % (name, "KILLED" if killed else "SURVIVED", l.split(" ", 1)[1] if " " in l else l))
    path = ROOT / "results" / "csim_mutants.csv"
    notes = {r["mutant"]: r.get("note", "") for r in csv.DictReader(open(path))} if path.exists() else {}
    for r in rows:                              # hand-written notes (equivalent mutants) survive a rerun
        r["note"] = notes.get(r["mutant"], "")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = "tag %s, %d mutants\n%s\n" % (a.tag, len(rows), "\n".join(lines))
    if err.strip():
        text += "[stderr]\n" + err
    (ROOT / "results" / "logs" / "csim_mutants.log").write_text(text, encoding="utf-8")
    print(text)
    surv = [r["mutant"] for r in rows if not r["killed"]]
    print("survivors:", surv or "none")
    return 1 if surv else 0


if __name__ == "__main__":
    sys.exit(main())
