"""Does add_noise reach the requested nu (measured at 30 Hz)? Writes results/phase1_noise_check.csv."""
import csv, os
import numpy as np, torch
from datasets import load, add_noise, FS
def nu30(x): return float(np.median(np.abs(np.diff(x))) * 100 / np.sqrt(FS))
st = load(("train", "val"), device="cpu")
rows = []
for k, r in enumerate(st.recs):
    a = int(st.starts[k]); x = st.x[a:a + r.n]
    row = dict(ds=r.ds, fs_native=round(r.fs_native, 1), nu_native=r.nu, nu_30hz=nu30(x.numpy()))
    for t in (2.0, 4.0, 6.0, 8.0):
        g = torch.Generator().manual_seed(k)
        y = add_noise(x[None], torch.tensor([r.nu]), torch.tensor([t]), torch.randn(1, r.n, generator=g))
        row["got_%g" % t] = nu30(y[0].numpy())
    rows.append(row)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase1_noise_check.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print("%-5s %6s %7s %7s | achieved nu for target 2 / 4 / 6 / 8 (median)" % ("ds", "fs", "nu_nat", "nu_30"))
for ds in sorted({r["ds"] for r in rows}):
    q = [r for r in rows if r["ds"] == ds]
    m = lambda k: np.median([r[k] for r in q])
    print("%-5s %6.0f %7.2f %7.2f | %.2f %.2f %.2f %.2f" % (ds, m("fs_native"), m("nu_native"), m("nu_30hz"), m("got_2"), m("got_4"), m("got_6"), m("got_8")))
