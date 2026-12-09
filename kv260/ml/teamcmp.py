"""Comparison with the team repository's model (github.com/benlenet/EECS298-Project, branch main, 30 Hz protocol).

The team's numbers use another protocol (target smoothed with 200 ms instead of 50 ms, output delay 100 ms instead of
267 ms, test = DS10 + DS32, native noise only), so they are re-measured here on common ground:
  neurons   datasets neither model trained on: DS32 (the team's test set; external for us), DS22-28, DS33, DS40-41
            (outside the team's gcamp-cortex selection; external for us); 164 neurons (the team excludes one DS32
            neuron with extreme dF/F, so it is left out for both)
  models    team: their GRU H = 16 retrained with their code and data pipeline (train.train defaults, 3 seeds) at their
            100 ms delay (D = 3) and at our 267 ms (D = 8); their predictions come from ~/team_predict.py
            ours: the deployed generalist (S0, d = 8, 3 seeds), our recipe at 100 ms (N2 SEP d = 3, 3 seeds), and the
            metadata-selected banks (P1: GCaMP8 bank for DS28 and DS32, interneuron bank for DS22-27 and DS33, spinal
            bank for DS40-41; fold models that never saw the dataset)
  inputs    each model gets its own pipeline's 30 Hz traces (team: frame averaging; ours: FFT resampling); added noise
            nu = 4 / 8 with the same rule on both grids (recordings with native nu >= the level left out)
  targets   ground-truth spikes binned on each model's own frame grid, smoothed with sigma 50 ms and 200 ms, delayed by
            the model's output delay
  metric    the team's definition: Pearson r per recording (recordings > 288 frames, after a 64-frame warm-up), mean per
            neuron, median over neurons; models paired per neuron (mean over seeds), 95% bootstrap (10,000) of the median
            paired difference
-> results/teamcmp.csv, results/teamcmp_pairs.csv
usage: python ml/teamcmp.py --team-preds <npz> --team-s005 <proc_common_s005 dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from datasets import load, make_target  # noqa: E402
from eval import noise_base  # noqa: E402
from metrics import predict  # noqa: E402
from n1_banks import CK as CKN1, s0  # noqa: E402
from n2_multihead import CK as CKN2, MHGRU, Head  # noqa: E402
from spec import SpecGRU  # noqa: E402

RES = os.path.join(ROOT, "results")
COMMON = ["DS22", "DS23", "DS24", "DS25", "DS26", "DS27", "DS28", "DS32", "DS33", "DS40", "DS41"]
CAT = {"DS32": "GCaMP8s", "DS28": "XCaMP-Gf", "DS40": "spinal", "DS41": "spinal"}
W, MINLEN = 64, 288
LEVELS = [None, 4.0, 8.0]


_FILE = None


def team_id(group):
    """our cell group -> (dataset, file stem) as the team names neurons ('DSxx-.../<file stem>'); from our manifest's
    file names (some CASCADE files have no underscore after 'CAttached', so the name cannot be rebuilt from the group)."""
    global _FILE
    if _FILE is None:
        man = json.load(open(os.path.join(r"C:\Users\areeb\sagru-work\processed", "manifest.json")))["recordings"]
        _FILE = {r["group"]: r["file"].replace(".mat", "") for r in man}
    return group.split(":", 1)[0], _FILE[group]


def rec_r(p, y, D):
    n = len(p)
    if n <= MINLEN:
        return np.nan
    a = p[W:]
    b = y[W - D:n - D]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def per_neuron(vals):
    out = {}
    for g, v in vals:
        if v == v:
            out.setdefault(g, []).append(v)
    return {g: float(np.mean(v)) for g, v in out.items()}


def our_models():
    def sep(d, s):
        m = MHGRU([d])
        m.load_state_dict(torch.load(os.path.join(CKN2, "sep%d_s%d.pt" % (d, s)), map_location="cpu", weights_only=False)["state"])
        return Head(m, 0)

    def bank(mid):
        m = SpecGRU(16, 1, "relu")
        m.load_state_dict(torch.load(os.path.join(CKN1, mid + ".pt"), map_location="cpu", weights_only=False)["state"])
        return m

    def bank_for(ds, s):
        if ds in ("DS32", "DS30", "DS31"):
            return bank("gcamp8_%s_a_s%d" % (ds, s))
        if ds in ("DS28", "DS29"):
            return bank("gcamp8_DS30_a_s%d" % s)
        if ds in ("DS40", "DS41"):
            return bank("spinal_%s_b_s%d" % (ds, s))
        return bank("interneurons_%s_b_s%d" % (ds, s))
    out = {}
    for s in (0, 1, 2):
        out[("ours: deployed generalist", 8, s)] = {None: s0(s)}
        out[("ours: recipe at 100 ms", 3, s)] = {None: sep(3, s)}
        out[("ours: metadata banks", 8, s)] = {ds: bank_for(ds, s) for ds in COMMON}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-preds", required=True)
    ap.add_argument("--team-s005", required=True)
    ap.add_argument("--write-nu0", default="", help="write the neuron -> native nu map for team_predict.py and exit")
    a = ap.parse_args()
    st = load(lambda r: r["split"] == "external" and r["ds"] in COMMON, kinds=("gauss",))
    if a.write_nu0:
        nu = {}
        for r in st.recs:
            ds, stem = team_id(r.group)
            nu.setdefault((ds, stem), []).append(r.nu)
        man = pd.read_csv(os.path.join(a.team_s005, "manifest.csv"))
        out = {}
        for nid in man.neuron_id:
            ds, stem = nid[:4], nid.split("/")[1]
            if (ds, stem) in nu:
                out[nid] = float(np.median(nu[(ds, stem)]))
        json.dump(out, open(a.write_nu0, "w"))
        print("nu0 for %d of %d team neurons" % (len(out), len(man)))
        return
    rows = []
    # ---- ours: own grid, own pipeline
    tg = {}
    for k, r in enumerate(st.recs):
        a0 = int(st.starts[k])
        s = st.s[a0:a0 + r.n].cpu().numpy()
        tg[k] = {50: make_target(s, "gauss", 0.05), 200: make_target(s, "gauss", 0.2)}
    for (name, D, seed), mp in our_models().items():
        for nu in LEVELS:
            lv = "native" if nu is None else "nu%g" % nu
            preds = {}
            for key, m in mp.items():
                m = m.cuda().eval()
                with torch.no_grad():
                    for y, _, k in predict(m, st, nu, "gauss", 0, noise_seed_base=noise_base(0)):
                        if key is None or st.recs[k].ds == key:
                            preds[k] = y
                m.cpu()
            for sg in (50, 200):
                vals = [(team_id(st.recs[k].group), rec_r(p, tg[k][sg], D)) for k, p in preds.items()]
                for (ds, stem), v in per_neuron(vals).items():
                    rows.append(dict(model=name, delay_ms=round(D * 1000 / 30), seed=seed, level=lv, sigma_ms=sg, ds=ds, neuron=stem, r=v))
        print(name, D, seed, "done", flush=True)
    # ---- team: their grid, their pipeline (predictions from team_predict.py)
    z = np.load(a.team_preds, allow_pickle=True)
    nids, lens = z["neuron_id"], z["lens"]
    off = np.concatenate([[0], np.cumsum(lens)])
    from_npz = {}
    for sg, d in ((200, "proc_common_s02"), (50, os.path.basename(a.team_s005.rstrip("/\\")))):
        zz = np.load(os.path.join(os.path.dirname(a.team_s005.rstrip("/\\")), d, "cascade_30hz.npz"))
        from_npz[sg] = zz["rate"]
    for key in z.files:
        if "|" not in key:
            continue
        run, lv = key.split("|")
        D = int(run.split("_D")[1])
        seed = int(run.split("_s")[1].split("_")[0])
        P = z[key]
        for sg in (50, 200):
            vals = []
            for i, nid in enumerate(nids):
                p = P[off[i]:off[i + 1]]
                if np.isnan(p).all():
                    continue
                y = from_npz[sg][off[i]:off[i + 1]]
                vals.append(((nid[:4], nid.split("/")[1]), rec_r(p, y, D)))
            for (ds, stem), v in per_neuron(vals).items():
                rows.append(dict(model="team: GRU H16 (their recipe)", delay_ms=round(D * 1000 / 30), seed=seed, level=lv, sigma_ms=sg,
                                 ds=ds, neuron=stem, r=v))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "teamcmp_rows.csv.gz"), index=False)
    d["cat"] = d.ds.map(lambda x: CAT.get(x, "interneurons"))
    g = d.groupby(["model", "delay_ms", "level", "sigma_ms", "cat", "ds", "neuron"]).r.mean().reset_index()
    both = set(g[g.model.str.startswith("team")].neuron) & set(g[g.model.str.startswith("ours")].neuron)
    g = g[g.neuron.isin(both)]
    summ = []
    for (m, D, lv, sg), x in g.groupby(["model", "delay_ms", "level", "sigma_ms"]):
        row = dict(model=m, delay_ms=D, level=lv, sigma_ms=sg, neurons=x.neuron.nunique(), all=round(float(x.r.median()), 4))
        for c, y in x.groupby("cat"):
            row[c] = round(float(y.r.median()), 4)
        summ.append(row)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(RES, "teamcmp.csv"), index=False)
    rng = np.random.default_rng(0)
    pairs = []
    comps = [("ours: recipe at 100 ms", 100, "team: GRU H16 (their recipe)", 100),
             ("ours: deployed generalist", 267, "team: GRU H16 (their recipe)", 267),
             ("ours: deployed generalist", 267, "team: GRU H16 (their recipe)", 100),
             ("ours: metadata banks", 267, "team: GRU H16 (their recipe)", 100),
             ("ours: metadata banks", 267, "team: GRU H16 (their recipe)", 267)]
    for a_, Da, b_, Db in comps:
        for (lv, sg), x in g.groupby(["level", "sigma_ms"]):
            A = x[(x.model == a_) & (x.delay_ms == Da)].set_index("neuron").r
            Bv = x[(x.model == b_) & (x.delay_ms == Db)].set_index("neuron").r
            j = (A - Bv).dropna().values
            if len(j) < 5:
                continue
            bs = np.median(j[rng.integers(0, len(j), (10000, len(j)))], axis=1)
            pairs.append(dict(a="%s (%d ms)" % (a_, Da), b="%s (%d ms)" % (b_, Db), level=lv, sigma_ms=sg, n=len(j),
                              median_diff=round(float(np.median(j)), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                              hi=round(float(np.percentile(bs, 97.5)), 4)))
    pd.DataFrame(pairs).to_csv(os.path.join(RES, "teamcmp_pairs.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.to_string(index=False))
    print(pd.DataFrame(pairs).to_string(index=False))


if __name__ == "__main__":
    main()
