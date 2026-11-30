"""Phase 6: switch cost per reconfiguration level, and whether it hides in the idle part of a 30 Hz frame.

Kernel-side costs come from the loop trip counts of the verified kernel hls/src/spikgru_top.cpp, assuming
every pipelined loop reaches II = 1 (not yet confirmed by synthesis: the AMD tools cannot run, see
env/TOOLCHAIN_REPORT.md). Labelled [analytic]. Assumptions, all to be replaced by synthesis or board numbers:
  * DEPTH = 25 cycles pipeline depth per loop (fill/drain), AXI_LAT = 100 cycles for the first m_axi beat
  * host-side AXI-Lite register write: not modelled (measured on the board in Phase 7)
L3 comes from results/board_l3_reload.csv when present [board] (stock k26-starter-kits bitstream, 1.87 MB).
L2 is given as a range [analytic, from board L3]: if the measured full load is fixed overhead plus a part that
scales with size, a partial bitstream of fraction f takes at least f x T_full and (being smaller) at most T_full.

Measured rows [board] (when the files exist) come from the KV260 runs of our bitstream: run_board_bench.py
(results/board_bench_<label>.csv, board_l01_<label>.csv), measure_l3.py --label spikgru, and the partial loads of AMD's
two-slot DFX example (measure_dfx.py; results/board_dfx_reload.csv if that run was valid, else the fpgautil rows of
results/board_dfx_attempt1.csv). For [board] rows the frame's busy time is the measured end-to-end p50 at that N.

usage: python hls/scripts/reconfig_model.py [--H 16 --C 4 --mhz 250 --n 1000 10000 57344] [--bench 250mhz_burst]
Writes results/phase6_reconfig.csv.
"""
import argparse
import csv
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results")
FRAME_MS = 1000.0 / 30
DEPTH, AXI_LAT = 25, 100


def payload_words(H, D=1):
    return 3 * H * D + 3 * H * H + 3 * H + H + H + 1


def payload_bits_packed(H, D=1, ww=12, wb=40):
    """Information actually needed per bank at the stored widths (the kernel moves int64 words)."""
    return (3 * H * D + 3 * H * H + H) * ww + (3 * H + H + 1) * wb


def board_l3():
    p = os.path.join(RES, "board_l3_reload.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    xm = [r for r in rows if r["cmd"] == "xmutil" and r["rc"] == "0"]
    unload = [int(r["us"]) / 1e3 for r in xm[0::2]]
    load = [int(r["us"]) / 1e3 for r in xm[1::2]]
    fpga = [int(r["us"]) / 1e3 for r in rows if r["cmd"] == "fpgautil" and r["rc"] == "0"]
    return dict(unload=st.median(unload) if unload else None, load=st.median(load) if load else None,
                fpgautil=st.median(fpga) if fpga else None, n=len(fpga))


def _csv(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def board_measured(label):
    """Measured switch costs on the KV260 (ms), keyed by name; None where a file is missing."""
    m = {"bench": {}, "l01": {}}
    for r in _csv("board_bench_%s.csv" % label):
        m["bench"].setdefault((int(r["n"]), int(r["paced"])), r)
    for r in _csv("board_l01_%s.csv" % label):
        m["l01"][(r["op"], int(r["n"]))] = r
    l3 = _csv("board_l3_reload_spikgru.csv")
    if l3:
        xm = [r for r in l3 if r["cmd"] == "xmutil" and r["rc"] == "0"]
        m["l3_fpgautil"] = st.median(int(r["us"]) / 1e3 for r in l3 if r["cmd"] == "fpgautil" and r["rc"] == "0")
        m["l3_xmutil"] = st.median(int(r["us"]) / 1e3 for r in xm[0::2]) + st.median(int(r["us"]) / 1e3 for r in xm[1::2])
    dfx = _csv("board_dfx_reload.csv")
    log = os.path.join(RES, "logs", "board_dfx_reload.log")
    valid = dfx and os.path.exists(log) and "RUN VALID: True" in open(log).read()
    if valid:
        for key, cmd, arg in (("l2_xmutil", "xmutil", "loadapp AES128"), ("l2_client", "dfx-mgr-client", "-load AES128")):
            v = [int(r["us"]) / 1e3 for r in dfx if r["cmd"] == cmd and r["arg"] == arg and r["rc"] == "0"]
            if v:
                m[key] = st.median(v)
    src = dfx if valid else _csv("board_dfx_attempt1.csv")
    v = [int(r["us"]) / 1e3 for r in src if r["cmd"] == "fpgautil" and r["rc"] == "0"]
    if v:
        m["l2_fpgautil"] = st.median(v)
        m["l2_fpgautil_src"] = "board_dfx_reload.csv" if valid else "board_dfx_attempt1.csv"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--C", type=int, default=4)
    ap.add_argument("--mhz", type=float, default=250)
    ap.add_argument("--n", nargs="+", type=int, default=[1000, 10000, 57344])
    ap.add_argument("--bench", default="250mhz_burst", help="label of the board_bench / board_l01 files")
    a = ap.parse_args()
    cyc_ns = 1e3 / a.mhz
    CH = math.ceil(a.H / a.C)
    W = payload_words(a.H)
    load_cyc = W + 6 * DEPTH + AXI_LAT                      # six pipelined loops in load_bank
    rows = []

    def add(level, what, N, cycles=None, ms=None, label="[analytic]", note="", run_ms=None):
        if ms is None:
            ms = cycles * cyc_ns / 1e6
        if run_ms is None:
            run_ms = (N * CH + DEPTH + AXI_LAT) * cyc_ns / 1e6 if N else None
        idle = FRAME_MS - run_ms if run_ms is not None else None
        rows.append(dict(level=level, what=what, N=N or "", cycles=cycles if cycles is not None else "", ms=round(ms, 6),
                         frame_busy_ms=round(run_ms, 4) if run_ms else "", idle_ms=round(idle, 3) if idle else "",
                         fits_idle=(ms <= idle) if idle else "", frames_lost=(max(0, math.ceil((ms - idle) / FRAME_MS)) if idle else ""),
                         label=label, note=note))

    for N in a.n:
        add("run", "RUN_FRAME (one frame, all neurons)", N, N * CH + DEPTH + AXI_LAT)
        add("L0", "global bank: AXI-Lite register write (kernel side)", N, 0, note="host write time not measured")
        add("L0", "per-neuron bank map: SET_BANKMAP", N, N + DEPTH + AXI_LAT)
        add("L0", "RESET_STATE (per-neuron mask)", N, N + DEPTH + AXI_LAT)
        add("L1", "LOAD_BANK into a shadow bank (%d words)" % W, N, load_cyc,
            note="packed information %d bits; kernel moves %d int64 words" % (payload_bits_packed(a.H), W))
        l3 = board_l3()
        if l3 and l3["fpgautil"]:
            add("L3", "full PL load, fpgautil -b (FPGA manager)", N, ms=l3["fpgautil"], label="[board]",
                note="stock k26-starter-kits bitstream (1.87 MB), median of %d" % l3["n"])
            add("L3", "xmutil unloadapp + loadapp (dfx-mgr, overlay)", N, ms=l3["unload"] + l3["load"], label="[board]",
                note="medians: unload %.1f ms, load %.1f ms" % (l3["unload"], l3["load"]))
            for frac in (0.10, 0.25):
                add("L2", "partial reconfig, RP = %d%% of device: lower bound f x T_full" % (100 * frac), N,
                    ms=frac * l3["fpgautil"], label="[analytic, from board L3]",
                    note="assumes no fixed overhead; partial bitstream size of our RP unknown")
            add("L2", "partial reconfig: upper bound T_full (fpgautil)", N, ms=l3["fpgautil"], label="[analytic, from board L3]",
                note="a partial bitstream is not larger than the full one")
    m = board_measured(a.bench)
    for N in a.n:
        b = m["bench"].get((N, 1)) or m["bench"].get((N, 0))
        if not b:
            continue
        run = float(b["e2e_p50_us"]) / 1e3
        lab, bl = "[board]", "board, %s" % a.bench
        add("run", "RUN_FRAME measured end to end (kernel p50 %.3f ms)" % (float(b["kernel_p50_us"]) / 1e3), N, ms=run,
            label=lab, run_ms=run, note="%s, %s, p99 %.3f ms" % (bl, "paced 30 Hz" if b["paced"] == "1" else "back to back",
                                                                  float(b["e2e_p99_us"]) / 1e3))
        rr = m["l01"].get(("reg_rw", 1))
        if rr:
            add("L0", "global bank: AXI-Lite register write (host)", N, ms=float(rr["host_p50_us"]) / 1e3, label=lab, run_ms=run, note=bl)
        for op, what in (("bankmap", "per-neuron bank map: SET_BANKMAP"), ("reset", "RESET_STATE (per-neuron mask)")):
            r = m["l01"].get((op, N))
            if r:
                add("L0", what + " (kernel)", N, ms=float(r["kernel_p50_us"]) / 1e3, label=lab, run_ms=run,
                    note="%s; p99 %.3f ms" % (bl, float(r["kernel_p99_us"]) / 1e3))
        r = next((v for (op, n), v in m["l01"].items() if op == "load_bank"), None)
        if r:
            add("L1", "LOAD_BANK into a shadow bank (%d words, kernel)" % W, N, ms=float(r["kernel_p50_us"]) / 1e3, label=lab,
                run_ms=run, note="%s; host side %.2f us" % (bl, float(r["host_p50_us"])))
        if "l2_fpgautil" in m:
            add("L2", "partial reconfig, 4.04 MB slot: fpgautil -b -f Partial", N, ms=m["l2_fpgautil"], label=lab, run_ms=run,
                note="AMD k26-dfx-2rp slot-0 partial (about half the device); %s" % m["l2_fpgautil_src"])
        for key, what in (("l2_xmutil", "partial reconfig via dfx-mgr: xmutil loadapp (slot)"),
                          ("l2_client", "partial reconfig via dfx-mgr: dfx-mgr-client -load (slot)")):
            if key in m:
                add("L2", what, N, ms=m[key], label=lab, run_ms=run, note="AMD k26-dfx-2rp, AES128 into slot 0")
        if "l3_fpgautil" in m:
            add("L3", "full PL load of our bitstream, fpgautil -b", N, ms=m["l3_fpgautil"], label=lab, run_ms=run,
                note="spikgru.bit.bin 7.80 MB uncompressed; median of 10")
            add("L3", "our app: xmutil unloadapp + loadapp", N, ms=m["l3_xmutil"], label=lab, run_ms=run, note="medians of 10")
    p = os.path.join(RES, "phase6_reconfig.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("%-4s N=%-6s %-58s %10.4f ms  idle %8s ms  fits %-5s lost %-3s %s %s" % (
            r["level"], r["N"], r["what"], r["ms"], r["idle_ms"], r["fits_idle"], r["frames_lost"], r["label"], r["note"]))


if __name__ == "__main__":
    main()
