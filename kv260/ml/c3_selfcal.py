"""Phase C3: per-neuron self-calibration of the response per spike, from the dF/F trace only (PROMPT_META.md section 5).

Fixed before any result:
  events      isolated events and their amplitudes exactly as in ml/c1_features.events (threshold 3.5 sigma over a
              running 8th-percentile baseline; isolated = no other onset within +-2 s)
  estimator   one-spike size a: amplitudes A_i are modelled as a mixture of components at k * a (k = 1, 2, 3) with
              s.d. sqrt(sigma_A^2 + (0.25 k a)^2), sigma_A = 1.2 * sigma (amplitude of a single event measured against a
              short baseline), weights by EM; a is chosen on a log grid (0.5 sigma ... 50 sigma, 120 points) by maximum
              likelihood. Confident iff n_iso >= 8, a >= 2 sigma, the one-spike component holds >= 5 events (sum of its
              posteriors, n1) and the relative standard error of a from that component, sd1 / (a sqrt(n1)), is < 0.15.
              Otherwise "calibration unknown" (gain unchanged). (A first rule, "the fit beats a single free Gaussian by
              a log-likelihood ratio >= 2", was replaced before any result: on smoke-test windows it rejected every
              window, because it tests quantization, which a scale estimate does not need.)
  reference   per bank, the median a over confident 60 s windows (native noise) of the bank's own training neurons:
              generalist -> EXC train; GCaMP8 bank -> the bank's training datasets (fold-specific for held-out tests);
              interneuron bank -> its fold's training datasets.
  correction  gain = reference / a; the host multiplies dF/F by the gain before the GRU (no kernel change).
  online      session start: the first 60 s (or the whole recording if shorter) are buffered and estimated; a confident
              estimate sets the gain directly and the buffered start is replayed with it. Afterwards, once per minute,
              the last 120 s are re-estimated; the gain moves only if the estimate is confident and differs by > 10%,
              by at most +-20% per step; every change is logged (frame, old, new).
  tests       on held-out data, evaluated against ground truth the calibrator never sees; native + nu 2/4/6/8, noise
              seed 0 (one realization: cheaper than the five seeds of ml/eval.py; labelled):
              scaling   dF/F x 0.5 / 0.75 / 1.5 / 2, whole recording and as a step at half time, generalist on EXC
                        validation: bias and r with and without calibration, time to recover after the step
              nochange  unmodified EXC validation recordings: gain changes > 10% after the session start, per
                        neuron-hour (false alarms)
              scatter   interneuron bank fold models (seed 0) on their held-out datasets, with and without calibration:
                        bias per dataset and its spread
              gcamp8    generalist on GCaMP8 (DS30-32) with calibration against the GCaMP8 bank fold models (seed 0)
              coverage  fraction of recordings with a confident session-start calibration, per group and noise level
  gate        keep if the median |bias| or the spread of bias across datasets falls by >= 50%, r drops by <= 0.005,
              and false alarms <= 1 per neuron per 10 hours.
usage: python ml/c3_selfcal.py -> results/c3_*.csv / .json
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from c1_features import events  # noqa: E402
from datasets import FS, add_noise, load  # noqa: E402
from eval import noise_base  # noqa: E402
from metrics import group_metrics  # noqa: E402
from n0_eval import event_stats  # noqa: E402
from n1_banks import CK as CKN1, by_groups, folds, manifest, s0  # noqa: E402
from spec import SpecGRU  # noqa: E402

RES = os.path.join(ROOT, "results")
GRID = None
LEVELS = [None, 2.0, 4.0, 6.0, 8.0]
START_S, UPD_S, WIN_S, CAP, DEAD = 60, 60, 120, 0.20, 0.10


def estimate(x):
    """-> (a, confident, n_iso, sigma) from a dF/F window."""
    sig, sm, base, on, amp, rise, decay, iso = events(x)
    A = amp[iso] if len(iso) else np.zeros(0)
    A = A[A > 0]
    n = len(A)
    if n < 8 or sig <= 0:
        return np.nan, False, n, sig
    sa = 1.2 * sig
    best = (-np.inf, np.nan, 0.0)
    for a in np.geomspace(0.5 * sig, 50 * sig, 120):
        mu = np.array([a, 2 * a, 3 * a])
        sd = np.sqrt(sa ** 2 + (0.25 * mu) ** 2)
        w = np.full(3, 1 / 3)
        for _ in range(30):
            lik = w * np.exp(-0.5 * ((A[:, None] - mu) / sd) ** 2) / sd
            post = lik / np.clip(lik.sum(1, keepdims=True), 1e-300, None)
            w = np.clip(post.mean(0), 1e-6, None)
            w /= w.sum()
        ll = float(np.log(np.clip((w * np.exp(-0.5 * ((A[:, None] - mu) / sd) ** 2) / sd).sum(1), 1e-300, None)).sum())
        if ll > best[0]:
            best = (ll, a, float(post[:, 0].sum()))
    a, n1 = best[1], best[2]
    sd1 = np.sqrt(sa ** 2 + (0.25 * a) ** 2)
    rse = sd1 / (a * np.sqrt(max(n1, 1e-9)))
    conf = bool(a >= 2 * sig and n1 >= 5 and rse < 0.15)
    return float(a), conf, n, sig


def reference(store, n_max=400, seed=0):
    """Median confident a over 60 s native windows of a store's neurons (at most n_max windows)."""
    rng = np.random.default_rng(seed)
    cands = []
    for k, r in enumerate(store.recs):
        a0 = int(store.starts[k])
        for s in range(64, r.n - 1800 + 1, 1800):
            cands.append((a0 + s))
    vals = []
    for j in rng.permutation(len(cands))[:n_max]:
        x = store.x[cands[j]:cands[j] + 1800].cpu().numpy().astype(np.float64)
        a, conf, _, _ = estimate(x)
        if conf:
            vals.append(a)
    return float(np.median(vals)) if vals else np.nan, len(vals)


def calibrate(x, ref, log=None):
    """Causal per-frame gain for one recording (session-start estimate, then minute updates)."""
    n = len(x)
    g = np.ones(n)
    cur = 1.0
    t0 = min(n, int(START_S * FS))
    a, conf, _, _ = estimate(x[:t0])
    if conf and np.isfinite(ref):
        cur = ref / a
        if log is not None:
            log.append((0, 1.0, cur, "start"))
    g[:] = cur
    for t in range(t0 + int(UPD_S * FS), n + 1, int(UPD_S * FS)):
        a, conf, _, _ = estimate(x[max(0, t - int(WIN_S * FS)):t])
        if not conf or not np.isfinite(ref):
            continue
        want = ref / a
        if abs(want / cur - 1) <= DEAD:
            continue
        new = cur * float(np.clip(want / cur, 1 - CAP, 1 + CAP))
        if log is not None:
            log.append((t, cur, new, "update"))
        cur = new
        g[t:] = cur
    return g


def noisy(store, k, nu, seed=0):
    rec = store.recs[k]
    a = int(store.starts[k])
    x = store.x[a:a + rec.n].cpu().clone()[None]
    if nu is not None:
        gen = torch.Generator().manual_seed(noise_base(seed) + 1000 * rec.i + int(100 * nu))
        eps = torch.randn(rec.n, generator=gen)[None]
        x = add_noise(x, torch.tensor([rec.nu]), torch.tensor([float(nu)]), eps, torch.ones_like(x, dtype=torch.bool))
    return x[0].numpy().astype(np.float64)


def run(model, store, nu, ref, scale=None, step=False, calib=True, logs=None):
    """Predictions for every recording of a store (native / noisy), optional synthetic scaling and calibration."""
    preds = []
    for k, rec in enumerate(store.recs):
        if nu is not None and rec.nu >= nu:
            continue
        x = noisy(store, k, nu)
        if scale is not None:
            if step:
                x[len(x) // 2:] *= scale
            else:
                x = x * scale
        g = calibrate(x, ref, logs.setdefault(k, []) if logs is not None else None) if calib else np.ones(len(x))
        with torch.no_grad():
            y = model(torch.tensor(x * g, dtype=torch.float32, device="cuda")[None])[0].cpu().numpy()
        tgt = store.targets["gauss"][int(store.starts[k]):int(store.starts[k]) + rec.n].cpu().numpy()
        preds.append((y, tgt, k))
    return preds


def summ(preds, store):
    gm = group_metrics(preds, store, 8)
    ev = event_stats(preds, store, 8)
    bt = sum(e["burst_true"] for e in ev.values())
    bi = sum(e["burst_inferred"] for e in ev.values())
    return dict(median_r=float(np.nanmedian([g["r"] for g in gm])), median_bias=float(np.nanmedian([g["bias"] for g in gm])),
                median_abs_bias=float(np.nanmedian([abs(g["bias"]) for g in gm])), burst_bias=(bi - bt) / bt if bt else np.nan,
                per_group={g["group"]: (g["r"], g["bias"], g["ds"]) for g in gm})


def lvname(nu):
    return "native" if nu is None else "nu%g" % nu


def main():
    t0 = time.time()
    out = {}
    train, val = load(("train",), device="cuda"), load(("val",), device="cuda")
    gen = s0(0).cuda().eval()
    ref_gen, n_ref = reference(train)
    out["reference"] = {"generalist (EXC train)": dict(a=ref_gen, n=n_ref)}
    print("reference generalist a = %.4f dF/F from %d confident windows" % (ref_gen, n_ref), flush=True)
    rows = []
    # --- scaling, no-change, coverage: generalist on EXC validation ----------------------------------------------------
    for nu in LEVELS:
        base = summ(run(gen, val, nu, ref_gen, calib=False), val)
        logs = {}
        cal = summ(run(gen, val, nu, ref_gen, calib=True, logs=logs), val)
        hours = sum(r.n for k, r in enumerate(val.recs) if nu is None or r.nu < nu) / FS / 3600
        changes = sum(1 for lg in logs.values() for e in lg if e[3] == "update")
        conf_start = sum(1 for lg in logs.values() if any(e[3] == "start" for e in lg)) / max(1, len(logs))
        rows.append(dict(test="nochange", level=lvname(nu), scale=1.0, step=0, r_off=base["median_r"], r_on=cal["median_r"],
                         bias_off=base["median_bias"], bias_on=cal["median_bias"], absbias_off=base["median_abs_bias"], absbias_on=cal["median_abs_bias"],
                         burst_off=base["burst_bias"], burst_on=cal["burst_bias"], updates_per_neuron_hour=changes / max(hours, 1e-9),
                         coverage_start=conf_start))
        print(rows[-1], flush=True)
        for sc in ((0.5, 0.75, 1.5, 2.0) if nu in (None, 4.0, 8.0) else ()):        # scaling at native, nu 4, nu 8
            for step in (False, True):
                b = summ(run(gen, val, nu, ref_gen, scale=sc, step=step, calib=False), val)
                c = summ(run(gen, val, nu, ref_gen, scale=sc, step=step, calib=True), val)
                rows.append(dict(test="scaling", level=lvname(nu), scale=sc, step=int(step), r_off=b["median_r"], r_on=c["median_r"],
                                 bias_off=b["median_bias"], bias_on=c["median_bias"], absbias_off=b["median_abs_bias"], absbias_on=c["median_abs_bias"],
                                 burst_off=b["burst_bias"], burst_on=c["burst_bias"], updates_per_neuron_hour="", coverage_start=""))
        print("  level %s done (%.0f s)" % (lvname(nu), time.time() - t0), flush=True)
    # --- scatter (interneuron bank, held-out) and GCaMP8 (generalist + calibration vs GCaMP8 bank) -------------------------
    man = manifest()
    for bank, dss in (("interneurons", None), ("gcamp8", None)):
        for h, tr, va, te in folds(bank, man):
            trs, tes = load(by_groups(tr), device="cuda"), load(by_groups(te), device="cuda")
            ck = torch.load(os.path.join(CKN1, "%s_%s_%s_s0.pt" % (bank, h, "b" if bank == "interneurons" else "a")), map_location="cuda", weights_only=False)
            bm = SpecGRU(16, 1, "relu").cuda().eval()
            bm.load_state_dict(ck["state"])
            ref_b, nb = reference(trs)
            out["reference"]["%s fold %s" % (bank, h)] = dict(a=ref_b, n=nb)
            for nu in (None, 4.0, 8.0):
                if bank == "interneurons":
                    b = summ(run(bm, tes, nu, ref_b, calib=False), tes)
                    c = summ(run(bm, tes, nu, ref_b, calib=True), tes)
                    rows.append(dict(test="scatter", level=lvname(nu), scale=h, step="", r_off=b["median_r"], r_on=c["median_r"],
                                     bias_off=b["median_bias"], bias_on=c["median_bias"], absbias_off=b["median_abs_bias"], absbias_on=c["median_abs_bias"],
                                     burst_off=b["burst_bias"], burst_on=c["burst_bias"], updates_per_neuron_hour="", coverage_start=""))
                else:
                    g0 = summ(run(gen, tes, nu, ref_gen, calib=False), tes)
                    g1 = summ(run(gen, tes, nu, ref_gen, calib=True), tes)
                    bb = summ(run(bm, tes, nu, ref_b, calib=False), tes)
                    rows.append(dict(test="gcamp8", level=lvname(nu), scale=h, step="", r_off=g0["median_r"], r_on=g1["median_r"],
                                     bias_off=g0["median_bias"], bias_on=g1["median_bias"], absbias_off=g0["median_abs_bias"], absbias_on=g1["median_abs_bias"],
                                     burst_off=g0["burst_bias"], burst_on=g1["burst_bias"], updates_per_neuron_hour="",
                                     coverage_start="bank r %.4f bias %.3f" % (bb["median_r"], bb["median_bias"])))
                print("  %s %s %s done (%.0f s)" % (bank, h, lvname(nu), time.time() - t0), flush=True)
    with open(os.path.join(RES, "c3_selfcal.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(out, open(os.path.join(RES, "c3_reference.json"), "w"), indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
