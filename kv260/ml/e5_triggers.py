"""Phase E5, simulated active sensing: which trigger spends a fast-sampling budget best? (descriptive; PROMPT_ENSEMBLE.md
7.1-7.3). Fixed before any result (EXPERIMENTS.md "Fourth round E5: triggers protocol fixed before results").

The E5 bound (EXPERIMENTS.md) shows that the scale gate cannot be reached with these estimators; this measures how the
triggers compare and how many fast windows are wasted, for docs/microscope_requirements.md.
  neurons    the fast indicators with a 120 Hz version and a positive true scale (E1): DS28-DS32; a session = one
             dataset's neurons over their first 20 minutes (or what exists), 30 Hz in normal mode
  windows    the scheduler switches a neuron to 120 Hz for W seconds (W = 2, 5, 10); total fast time <= B of the
             session's neuron-time (B = 2%, 5%, 10%), paced: by time t at most B x t (+ one window) of fast time
  triggers   random       window starts uniform over the neuron's time (per-neuron budget B)
             onset_L      a rise detected on the 30 Hz trace (3.5 sigma onset, C1 / C3 detector) starts a window L
                          30 Hz frames later (L = 0, 1, 3: microscope latency); per-neuron budget B, paced
             uncertainty  pooled budget: every minute, the minute's windows go to the neurons of the session whose
                          current step-counting estimate is unknown or has the largest relative s.e.; random start times
                          within the minute (the E2 statistical-uncertainty signal)
             disagreement (added after E3 passed HE3): window when the NCL lambda = 1 experts' spread exceeds the
                          neuron's running 95th percentile; available 267 ms after the frame; paced as onset
  estimate   step counting (ml/e2_scale.est_c) on the 120 Hz data inside the neuron's windows so far, at 2, 5, 10 and
             20 minutes of session time; error = |log(estimate / true 120 Hz scale)|
  metrics    share of neurons within 15% (and confident) at each time; median error; wasted windows (no event onset
             inside the window); native, nu 2, nu 4 (noise seed 0, per-sqrt(Hz) rule at each rate)
-> results/e5_triggers.csv
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2_scale as e2  # noqa: E402

RES = os.path.join(HERE, "..", "results")
WORK = r"C:\Users\areeb\sagru-work"
DSS = ["DS28", "DS29", "DS30", "DS31", "DS32"]
TIMES = [2, 5, 10, 20]
BUDGETS, WINS = (0.02, 0.05, 0.10), (2, 5, 10)
TRIGGERS = ["random", "onset_L0", "onset_L1", "onset_L3", "uncertainty"]
LEVELS = [None, 2.0, 4.0]
SESSION_MIN = 20.0


def onsets(x, fs):
    sig = np.median(np.abs(np.diff(x))) / e2.MAD_DIFF
    from scipy.ndimage import gaussian_filter1d, percentile_filter
    sm = gaussian_filter1d(x, fs / 30.0)
    base = percentile_filter(sm, 8, size=max(3, int(round(10 * fs))), mode="nearest")
    d = sm - base
    hi, lo = d >= 3.5 * sig, d < 1.0 * sig
    on, armed, last, disarm, gap = [], True, -10 ** 9, 0, int(round(0.5 * fs))
    for t in np.nonzero(hi[1:] & ~hi[:-1])[0] + 1:
        if not armed and lo[disarm:t].any():
            armed = True
        if armed:
            if t - last >= gap:
                on.append(t)
                last = t
            armed = False
            disarm = t
    return np.array(on, int)


def neuron_data(group, recs120, recs30, z120, z30, nu, seed=0):
    """Concatenated session (<= 20 min): list of (t0 seconds, x120, x30) per recording, noisy at nu."""
    out, t = [], 0.0
    for r120, r30 in zip(recs120, recs30):
        if t >= SESSION_MIN * 60:
            break
        if nu is not None and r120["nu"] >= nu:
            continue
        x120 = e2.noisy(z120["x%d" % r120["i"]].astype(np.float64), 120.0, r120["nu"], nu, seed, r120["i"])
        x30 = e2.noisy(z30["x%d" % r30["i"]].astype(np.float64), 30.0, r30["nu"], nu, seed + 7, r30["i"])
        dur = min(len(x120) / 120.0, SESSION_MIN * 60 - t)
        out.append((t, x120[:int(dur * 120)], x30[:int(dur * 30)]))
        t += dur
    return out


_ENS = None


def disagreement(x30):
    """Spread across the NCL lambda = 1 (seed 0) experts at each 30 Hz output time (all experts at d = 8, so the
    spread at time t concerns target t - 8 and is available at t). CPU torch."""
    global _ENS
    import torch
    if _ENS is None:
        from e3_ncl import CK as CKE3, Ensemble
        ck = torch.load(os.path.join(CKE3, "ncl_l10_s0.pt"), map_location="cpu", weights_only=False)
        _ENS = Ensemble(0, 0)
        _ENS.load_state_dict(ck["state"])
        _ENS.eval()
    with torch.no_grad():
        y = _ENS(torch.from_numpy(x30.astype(np.float32))[None])[0].numpy()
    return y.std(-1)


def windows_for(trigger, data, B, W, rng):
    """Per-neuron triggers -> list of (session start time s) of fast windows."""
    total = sum(len(x30) / 30.0 for _, _, x30 in data)
    n_max = int(B * total / W)
    if n_max == 0:
        return []
    if trigger == "random":
        cands = []
        for t0, x120, _ in data:
            d = len(x120) / 120.0
            if d > W:
                cands += list(t0 + rng.uniform(0, d - W, size=max(1, int(d / W))))
        rng.shuffle(cands)
        return sorted(cands[:n_max])
    if trigger == "disagreement":
        # a window starts when the experts' spread exceeds the 95th percentile of the neuron's spread so far
        # (first threshold after 60 s, then refreshed every 60 s from all past frames); paced as the onset trigger
        starts, used, past = [], 0.0, []
        for t0, x120, x30 in data:
            d = len(x120) / 120.0
            sd = disagreement(x30)
            thr, next_upd = np.inf, 0
            for t in range(len(sd)):
                s = t0 + t / 30.0
                if s >= 60 and t >= next_upd:
                    allp = np.concatenate(past + [sd[:t]]) if past or t else np.zeros(0)
                    thr = float(np.percentile(allp, 95)) if len(allp) else np.inf
                    next_upd = t + 1800
                if sd[t] <= thr or (t > 0 and sd[t - 1] > thr):
                    continue
                if s - t0 + W > d or (starts and s < starts[-1] + W):
                    continue
                if used + W > B * (s + W) + W or len(starts) >= n_max:
                    continue
                starts.append(s)
                used += W
            past.append(sd)
        return starts
    L = int(trigger.split("_L")[1])
    starts, used = [], 0.0
    for t0, x120, x30 in data:
        d = len(x120) / 120.0
        for o in onsets(x30, 30.0):
            s = t0 + (o + L) / 30.0
            if s - t0 + W > d or (starts and s < starts[-1] + W):
                continue
            if used + W > B * (s + W) + W or len(starts) >= n_max:
                continue
            starts.append(s)
            used += W
    return starts


def segments(data, starts, W, upto):
    segs = []
    for s in starts:
        if s + W > upto * 60:
            continue
        for t0, x120, _ in data:
            if t0 <= s < t0 + len(x120) / 120.0:
                a = int((s - t0) * 120)
                seg = x120[a:a + int(W * 120)]
                if len(seg) >= int(W * 120) - 1:
                    segs.append((seg, None, 120.0))
                break
    return segs


def wasted(segs):
    """Share of fast windows with no event onset inside (detector of C1 / C3 on the 120 Hz window)."""
    if not segs:
        return np.nan
    return float(np.mean([len(onsets(seg, 120.0)) == 0 for seg, _, _ in segs]))


def run_dataset(job):
    ds, groups, true, man120, man30 = job
    z120 = np.load(os.path.join(WORK, "processed_120", "traces.npz"))
    z30 = np.load(os.path.join(WORK, "processed", "traces.npz"))
    rows = []
    for nu in LEVELS:
        lv = "native" if nu is None else "nu%g" % nu
        data = {g: neuron_data(g, man120[g], man30[g], z120, z30, nu) for g in groups}
        data = {g: d for g, d in data.items() if d}
        for B in BUDGETS:
            for W in WINS:
                for trig in TRIGGERS:
                    rng = np.random.default_rng(0)
                    if trig != "uncertainty":
                        starts = {g: windows_for(trig, d, B, W, rng) for g, d in data.items()}
                    else:
                        starts = {g: [] for g in data}
                        dur = {g: sum(len(x30) / 30.0 for _, _, x30 in d) for g, d in data.items()}
                        per_min = B * 60.0 * len(data) / W
                        carry = 0.0
                        for minute in range(int(SESSION_MIN)):
                            carry += per_min
                            k = int(carry)
                            carry -= k
                            live = [g for g in data if dur[g] > (minute + 1) * 60]
                            if not live or k == 0:
                                continue
                            if minute % 5 == 0:                       # estimates refreshed every 5 minutes
                                score = {}
                                for g in data:
                                    segs = segments(data[g], starts[g], W, minute)
                                    q, c, n, H, sz = e2.est_c(segs) if segs else (np.nan, False, 0, np.zeros(0), 0.0)
                                    score[g] = np.inf if not c else float(np.sqrt(1.0 / max(n, 1)))
                            for g in sorted(live, key=lambda g: -score[g])[:k]:
                                s = minute * 60 + rng.uniform(0, 60 - W)
                                starts[g].append(s)
                    for T in TIMES:
                        errs, conf, waste = [], 0, []
                        for g, d in data.items():
                            segs = segments(d, starts[g], W, T)
                            if segs:
                                q, c, n, _, _ = e2.est_c(segs)
                                waste.append(wasted(segs))
                            else:
                                q, c = np.nan, False
                            if c and q > 0:
                                errs.append(abs(np.log(q / true[g])))
                                conf += 1
                        within = sum(1 for e_ in errs if e_ <= 0.14) / max(1, len(data))
                        rows.append(dict(ds=ds, level=lv, budget=B, window_s=W, trigger=trig, minutes=T, neurons=len(data),
                                         confident=round(conf / max(1, len(data)), 3), within15=round(within, 3),
                                         median_err=round(float(np.median(errs)), 4) if errs else "",
                                         wasted=round(float(np.nanmean(waste)), 3) if waste else ""))
    print("%s done" % ds, flush=True)
    return rows


def main():
    import argparse
    global TRIGGERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--triggers", nargs="+", default=TRIGGERS)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    TRIGGERS = a.triggers
    ts = pd.read_csv(os.path.join(RES, "e1_truescale.csv"))
    ts = ts[ts.rate.astype(str) == "120"].assign(sta=lambda d: pd.to_numeric(d.sta_amp, errors="coerce"))
    m120 = json.load(open(os.path.join(WORK, "processed_120", "manifest.json")))["recordings"]
    m30 = {r["i"]: r for r in json.load(open(os.path.join(WORK, "processed", "manifest.json")))["recordings"]}
    jobs = []
    for ds in DSS:
        t = ts[(ts.ds == ds) & (ts.sta > 0)]
        groups = sorted(t.group)
        man120 = {g: [r for r in m120 if r["group"] == g] for g in groups}
        man30 = {g: [m30[r["i30"]] for r in man120[g]] for g in groups}
        jobs.append((ds, groups, dict(zip(t.group, t.sta)), man120, man30))
    rows = []
    with Pool(len(jobs), initializer=_set_triggers, initargs=(TRIGGERS,)) as p:
        for r in p.imap_unordered(run_dataset, jobs):
            rows += r
    out = os.path.join(RES, "e5_triggers.csv")
    new = pd.DataFrame(rows)
    if a.append and os.path.exists(out):
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.to_csv(out, index=False)


def _set_triggers(t):
    global TRIGGERS
    TRIGGERS = t


if __name__ == "__main__":
    main()
