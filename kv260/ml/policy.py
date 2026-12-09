"""Phase 3 switching policy on drifting noise (8.2.6). Validation split only.

usage: python policy.py <family> <seed>     family: S1 (or an S2 tag such as S2a); S0 and S3_cond are always compared
Writes results/phase3_policy_<family>_s<seed>.json

Hardware model: one hidden state per neuron that is carried across bank switches (or zeroed on a
switch). Three banks (low / mid / high specialists), chosen per frame. Estimator: clipped mean |diff|
(EMA, 10 s window, ml/estimator.py). Bands: low <= 3 < mid <= 5 < high. Policy: switch when nu-hat
crosses a boundary by more than HYST (hysteresis) and the last switch is older than DWELL; prefetch
when nu-hat is within EPS of a boundary and has been moving towards it for 1 s.
Scenarios (nu(t), low base >= native nu): step 2 -> 7 at half time; ramp 2 -> 7 over the middle half;
bleach 2 -> 7 saturating exponential; osc 3 + 1.2 sin(2 pi t / 20 s) around the low/mid boundary.
Reported: median r per scenario over cell groups (from 30 s on), switches per minute, prefetch hits,
wasted prefetches. References: oracle (true band, no lag), S0 (no switching), S3_cond fed with nu-hat.
"""
import json
import os
import sys

import numpy as np
import torch

from datasets import FS, load
from estimator import Ema, band, make_noisy
from metrics import pearson
from spec import SpecGRU
from spec_run import ARCH, CK3

WARM_S, DWELL_S, HYST, EPS, EST_S = 30.0, 5.0, 0.3, 0.7, 10.0
D, KIND = ARCH["delay"], ARCH["kind"]
BANDS = ("low", "mid", "high")


def load_model(name, seed):
    c = torch.load(os.path.join(CK3, "%s_s%d.pt" % (name, seed)), map_location="cpu", weights_only=False)
    m = SpecGRU(c["H"], c["D"], c["out"], c["rank"], c["cond"])
    m.load_state_dict(c["state"])
    return m.eval()


class Bank:
    """Stacked weights of several SpecGRU models, stepped frame by frame with a per-row bank index."""

    def __init__(self, models, device="cuda"):
        ws = [m.weights() for m in models]
        with torch.no_grad():
            self.Wi = torch.stack([w[0] for w in ws]).to(device)
            self.Wh = torch.stack([w[1] for w in ws]).to(device)
            self.bi, self.bh = [torch.stack([getattr(m, n) for m in models]).to(device) for n in ("b_ih", "b_hh")]
            self.gain, self.off = [torch.stack([getattr(m, n) for m in models]).to(device).squeeze(-1) for n in ("in_gain", "in_off")]
            self.ro, self.rb = [torch.stack([getattr(m, n) for m in models]).to(device) for n in ("ro_w", "ro_b")]
        self.H, self.out = models[0].H, models[0].out

    @torch.no_grad()
    def run(self, x, b):
        """x (B, T) float, b (B, T) bank index per row and frame -> y (B, T); state carried across switches."""
        B, T = x.shape
        H = self.H
        h = torch.zeros(B, H, device=x.device)
        ys = []
        for t in range(T):
            bt = b[:, t]
            xt = (x[:, t] * self.gain[bt] + self.off[bt])[:, None]
            Wh = self.Wh[bt]
            hh = torch.bmm(Wh, h[:, :, None])[..., 0]
            xx = self.Wi[bt][:, :, 0] * xt
            a = xx + self.bi[bt] + hh + self.bh[bt]
            r, z = torch.sigmoid(a[:, :H]), torch.sigmoid(a[:, H:2 * H])
            n = torch.tanh(xx[:, 2 * H:] + self.bi[bt][:, 2 * H:] + r * (hh[:, 2 * H:] + self.bh[bt][:, 2 * H:]))
            h = (1 - z) * n + z * h
            o = (h * self.ro[bt]).sum(1) + self.rb[bt][:, 0]
            ys.append(torch.nn.functional.softplus(o) if self.out == "softplus" else torch.relu(o))
        return torch.stack(ys, 1)


def scenarios(n, kind):
    t = np.arange(n) / FS
    T = n / FS
    if kind == "step":
        return np.where(t < T / 2, 2.0, 7.0)
    if kind == "ramp":
        return np.clip(2.0 + 5.0 * (t - T / 4) / (T / 2), 2.0, 7.0)
    if kind == "bleach":
        return 2.0 + 5.0 * (1 - np.exp(-t / (T / 3)))
    return 3.0 + 1.2 * np.sin(2 * np.pi * t / 20.0)


def policy_bands(nh, hyst, dwell, boundaries=(3.0, 5.0)):
    """Bank index per frame from nu-hat (hysteresis, minimum dwell); prefetch statistics.

    hits: switches whose target had been prefetched; misses: switches without a prefetch;
    wasted: prefetches not followed by a matching switch within 30 s (or by the opposite switch).
    """
    n = len(nh)
    b = np.zeros(n, int)
    cur, last = 0, -10 ** 9
    issued = None
    st = dict(hits=0, misses=0, wasted=0, switches=0)
    w = int(FS)
    trend = np.zeros(n)
    trend[w:] = nh[w:] - nh[:-w]
    for t in range(n):
        v = nh[t]
        if np.isnan(v):
            b[t] = cur
            continue
        up = boundaries[cur] if cur < 2 else None
        dn = boundaries[cur - 1] if cur > 0 else None
        new = cur
        if t - last >= dwell * FS:
            if up is not None and v > up + hyst:
                new = cur + 1
            elif dn is not None and v < dn - hyst:
                new = cur - 1
        if new != cur:
            st["switches"] += 1
            d = "up" if new > cur else "down"
            if issued is not None and issued[0] == d:
                st["hits"] += 1
            else:
                st["misses"] += 1
                st["wasted"] += issued is not None
            issued, cur, last = None, new, t
        elif issued is None:
            if up is not None and up - EPS < v < up + hyst and trend[t] > 0:
                issued = ("up", t)
            elif dn is not None and dn - hyst < v < dn + EPS and trend[t] < 0:
                issued = ("down", t)
        elif t - issued[1] > 30 * FS:
            st["wasted"] += 1
            issued = None
        b[t] = cur
    return b, st


def main():
    fam, seed = sys.argv[1], int(sys.argv[2])
    store = load(("val",), device="cpu")
    models = [load_model("%s_%s" % (fam, b), seed) for b in BANDS]
    S0, S3 = load_model("S0", seed), load_model("S3_cond", seed)
    bank = Bank(models)
    single = Bank([S0])
    rows = [(k, r) for k, r in enumerate(store.recs) if r.n >= 3600]
    print("%d recordings of at least 120 s" % len(rows), flush=True)
    res = {}
    for kind in ("step", "ramp", "bleach", "osc"):
        preds = {k: {} for k in ("policy_carry", "policy_reset", "oracle", "S0", "S3_nuhat")}
        stats = dict(switches=0, hits=0, misses=0, wasted=0, minutes=0.0)
        tg_all = {}
        # all recordings of one scenario together (pad to the longest)
        T = max(r.n for _, r in rows)
        X, NH, BB, ORA, KE = [], [], [], [], []
        for k, r in rows:
            a = int(store.starts[k])
            x = store.x[a:a + r.n].numpy().astype(np.float64)
            nu = np.maximum(scenarios(r.n, kind), r.nu)
            y = make_noisy(x, r.nu, nu, 21 + r.i)
            nh = Ema(int(EST_S * FS)).run(y)
            b, s = policy_bands(nh, HYST, DWELL_S)
            stats["switches"] += s["switches"]
            stats["hits"] += s["hits"]
            stats["misses"] += s["misses"]
            stats["wasted"] += s["wasted"]
            stats["minutes"] += r.n / FS / 60
            X.append(y.astype(np.float32)); NH.append(nh); BB.append(b); ORA.append(np.digitize(nu, (3.0, 5.0))); KE.append((k, r))
        def pad(arr, fill):
            return np.stack([np.concatenate([a, np.full(T - len(a), fill, a.dtype)]) for a in arr])
        xt = torch.from_numpy(pad(X, 0.0)).cuda()
        bt = torch.from_numpy(pad(BB, 0)).cuda()
        ot = torch.from_numpy(pad(ORA, 0)).cuda()
        out = {}
        out["policy_carry"] = bank.run(xt, bt)
        out["oracle"] = bank.run(xt, ot)
        out["S0"] = single.run(xt, torch.zeros_like(bt))
        nu_t = torch.from_numpy(pad([np.nan_to_num(v, nan=2.0) for v in NH], 2.0).astype(np.float32)).cuda()
        out["S3_nuhat"] = run_cond(S3, xt, nu_t)
        res_k = {}
        for name, Y in out.items():
            groups = {}
            for i, (k, r) in enumerate(KE):
                y = Y[i, :r.n].cpu().numpy()
                t = store.targets[KIND][int(store.starts[k]):int(store.starts[k]) + r.n].numpy()
                idx = np.arange(int(WARM_S * FS) + D, r.n)
                g = groups.setdefault(r.group, [[], []])
                g[0].append(y[idx])
                g[1].append(t[idx - D])
            rs = np.array([pearson(np.concatenate(p) * 30, np.concatenate(q) * 30) for p, q in groups.values()])
            rs = rs[np.isfinite(rs)]
            res_k[name] = dict(median_r=float(np.median(rs)), n_groups=int(len(rs)))
        stats["switches_per_min"] = stats["switches"] / stats["minutes"]
        res[kind] = dict(result=res_k, stats=stats)
        print(kind, {k: round(v["median_r"], 4) for k, v in res_k.items()}, stats, flush=True)
    json.dump(dict(family=fam, seed=seed, results=res, settings=dict(HYST=HYST, DWELL_S=DWELL_S, EPS=EPS, EST_S=EST_S)),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3_policy_%s_s%d.json" % (fam, seed)), "w"), indent=1)


@torch.no_grad()
def run_cond(m, x, nu):
    """S3 with a time-varying noise estimate, frame by frame."""
    wi, wh = m.weights()
    H = m.H
    wi, wh, bi, bh = [w.cuda() for w in (wi, wh, m.b_ih, m.b_hh)]
    ro, rb = m.ro_w.cuda(), m.ro_b.cuda()
    g, o = m.in_gain.cuda(), m.in_off.cuda()
    B, T = x.shape
    h = torch.zeros(B, H, device=x.device)
    ys = []
    for t in range(T):
        xf = torch.cat([(x[:, t:t + 1] * g + o), (nu[:, t:t + 1] / 8.0)], 1)
        hh = h @ wh.t()
        xx = xf @ wi.t()
        a = xx + bi + hh + bh
        r, z = torch.sigmoid(a[:, :H]), torch.sigmoid(a[:, H:2 * H])
        n = torch.tanh(xx[:, 2 * H:] + bi[2 * H:] + r * (hh[:, 2 * H:] + bh[2 * H:]))
        h = (1 - z) * n + z * h
        o_ = h @ ro + rb[0]
        ys.append(torch.nn.functional.softplus(o_) if m.out == "softplus" else torch.relu(o_))
    return torch.stack(ys, 1)


if __name__ == "__main__":
    main()
