"""Tables for the GPU run: FPGA (sagru_host2 stream / streamens rows) against the tuned GPU (gpu_bench.py rows).

usage: python sw/baselines/gpu_tables.py --gpu results/gpu/g0_*.csv --fpga results/gpu/g1_c8.csv [--fpga-label g1c8] [--mhz 250]

A cell is "median of the runs' medians / median of the runs' p99s" in microseconds. The win rule of the
pre-registration is applied strictly: a platform wins the median (or the p99) of a cell only if every one of its
runs is better than every run of the other platform; anything else is a split.
"""
import argparse
import collections
import csv
import glob
import statistics as st

SIZES = [100, 1000, 10000, 30000, 57344]


def gpu_rows(paths):
    out = []
    for pat in paths:
        for p in glob.glob(pat):
            for r in csv.DictReader(open(p)):
                if not r.get("p50_us") or r["step"] in ("idle",):
                    continue
                w, paced = r["what"], r.get("paced") == "1"
                if r["step"] not in ("fused-zc", "fused-ro", "fused-ens"):
                    continue
                if "no ping" in (r.get("note") or ""):
                    continue
                key = {"m1": "M1 paced" if paced else "M1 b2b", "m2": "M2 K=%s" % r["k"], "m5": "M5 paced" if paced else "M5 b2b",
                       "m5s": "M5 stream K=%s" % r["k"], "ens_m1": "ENS M1 paced" if paced else "ENS M1 b2b", "ens_m2": "ENS M2 K=%s" % r["k"]}.get(w)
                if key:
                    out.append(dict(plat="gpu", cfg="tuned", key=key, n=int(r["n"]), p50=float(r["p50_us"]), p99=float(r["p99_us"]),
                                    mx=float(r["max_us"]), cpu=float(r["cpu_us_per_frame"] or 0)))
    return out


def fpga_rows(paths, mhz):
    out, bad = [], 0
    for pat in paths:
        for p in glob.glob(pat):
            rd = csv.reader(open(p))
            head = None
            for row in rd:
                if not row:
                    continue
                if row[0] == "label":
                    head = row
                    continue
                if head is None or len(row) != len(head):
                    continue
                r = dict(zip(head, row))
                if abs(float(r["mhz"]) - mhz) > 0.5:
                    continue
                bad += int(r["mismatches"]) + int(r["avg_mismatches"]) + int(r["ro_mismatches"])
                ens, sched, paced, ro = r["mode"] == "ens", r["sched"], r["paced"] == "1", r["ro"] == "1" or "+rok" in r["sched"]
                base = sched.split("+")[0]
                pre = "ENS " if ens else ""
                if base == "stream":
                    key = ("M5 stream K=%s" % r["k"]) if ro else (pre + "M2 K=%s" % r["k"])
                else:
                    key = (("M5 " if ro else pre + "M1 ") + ("paced" if paced else "b2b"))
                out.append(dict(plat="fpga", cfg=sched, key=key, n=int(r["units"]), p50=float(r["lat_p50"]), p99=float(r["lat_p99"]),
                                mx=float(r["lat_max"]), cpu=float(r["cpu_per_frame_us"]), keff=int(r["k_eff"]), work=float(r["work_per_frame_us"])))
    return out, bad


def cell(rows):
    if not rows:
        return None
    return dict(p50=st.median(r["p50"] for r in rows), p99=st.median(r["p99"] for r in rows), mx=max(r["mx"] for r in rows),
                p50s=[r["p50"] for r in rows], p99s=[r["p99"] for r in rows], runs=len(rows), cpu=st.median(r["cpu"] for r in rows),
                work=st.median(r.get("work", 0) for r in rows))


def verdict(a, b, f):
    """a, b: cells; f: 'p50s' or 'p99s'. Returns 'F' (first wins), 'G' (second wins) or 'split'."""
    if max(a[f]) < min(b[f]):
        return "FPGA"
    if max(b[f]) < min(a[f]):
        return "GPU"
    return "split"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", nargs="+", required=True)
    ap.add_argument("--fpga", nargs="+", required=True)
    ap.add_argument("--mhz", type=float, default=250.0)
    a = ap.parse_args()
    g = gpu_rows(a.gpu)
    f, bad = fpga_rows(a.fpga, a.mhz)
    print("FPGA rows %d (mismatches in them: %d), GPU rows %d\n" % (len(f), bad, len(g)))
    keys = []
    for r in f + g:
        if r["key"] not in keys:
            keys.append(r["key"])
    order = lambda k: (k.startswith("ENS"), k.split()[0] if not k.startswith("ENS") else k.split()[1], "paced" in k, int(k.split("=")[1]) if "=" in k else 0)
    for key in sorted(keys, key=order):
        sizes = sorted({r["n"] for r in f + g if r["key"] == key})
        cfgs = []
        for r in f:
            if r["key"] == key and r["cfg"] not in cfgs:
                cfgs.append(r["cfg"])
        print("**%s** (us, median of run medians / median of run p99s; max over runs)\n" % key)
        print("| N | " + " | ".join("FPGA %s" % c for c in cfgs) + " | tuned GPU | median | p99 |")
        print("|---|" + "---|" * (len(cfgs) + 3))
        for n in sizes:
            gc = cell([r for r in g if r["key"] == key and r["n"] == n])
            fcs = [cell([r for r in f if r["key"] == key and r["n"] == n and r["cfg"] == c]) for c in cfgs]
            best = min([c for c in fcs if c], key=lambda c: c["p50"], default=None)
            fm = lambda c: "%.1f / %.1f (max %.0f; %d runs)" % (c["p50"], c["p99"], c["mx"], c["runs"]) if c else "-"
            v50 = verdict(best, gc, "p50s") if best and gc else ""
            v99 = verdict(best, gc, "p99s") if best and gc else ""
            print("| %s | %s | %s | %s | %s |" % ("{:,}".format(n), " | ".join(fm(c) for c in fcs), fm(gc), v50, v99))
        print()
    # host CPU per frame in streaming
    print("**Host CPU and work per frame in streaming, FPGA** (us)\n")
    print("| N | K | CPU per frame | work per frame |")
    print("|---|---|---|---|")
    for key in sorted([k for k in keys if k.startswith("M2")], key=order):
        for n in sorted({r["n"] for r in f if r["key"] == key}):
            c = cell([r for r in f if r["key"] == key and r["n"] == n])
            print("| %s | %s | %.0f | %.0f |" % ("{:,}".format(n), key.split("=")[1], c["cpu"], c["work"]))


if __name__ == "__main__":
    main()
