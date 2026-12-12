"""Final evaluation on the TEST split (run once, after every design choice was fixed on validation).

Models:
  deployed   bank 0 of the kernel (Phase 3 S0 generalist, GRU H=16 d=8 relu), float [float-sim] and the
             bit-exact integer model used by the kernel [fixed-sim] (12-bit weights, <12,2> state, 1024-entry tables).
             A check asserts that the integer model's parameters equal the kernel's LOAD_BANK payload for bank 0.
  finalists  Phase 2 GRU H=16 d=8 relu, seeds 0, 1, 3 (float), for the comparison with the CNN (H1)
  cnn        Phase 2 non-causal CNN reference (float, one seed)
Metrics as ml/eval.py: median r (and error, bias) per level, native + nu 2/4/6/8, five noise seeds per noisy level.

usage: python ref/final_test.py -> results/final_test.json, results/logs/final_test.log
       SAGRU_CKPT (default: this folder's ckpt/) and SAGRU_FINAL_OUT (default: results/final_test.json) override the paths.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ml"))
from datasets import load  # noqa: E402
from eval import evaluate, make  # noqa: E402
from export_golden import payload, spec_arrays  # noqa: E402
from fixed_gru import FixedGRU, Spec  # noqa: E402
from fxp import Fmt  # noqa: E402
from spec import SpecGRU  # noqa: E402

CKPT = os.environ.get("SAGRU_CKPT", os.path.join(ROOT, "ckpt"))     # the repo's ckpt/ unless overridden
CK3 = os.path.join(CKPT, "phase3")
CK2 = os.path.join(CKPT, "phase2")
# The Phase 2 CNN reference behind results/final_test.json. It used to be picked as the newest-mtime CNN checkpoint,
# which a git checkout scrambles.
CNN_REF = "903f0f0b8a35.pt"
OUT = os.environ.get("SAGRU_FINAL_OUT", os.path.join(ROOT, "results", "final_test.json"))
FINALISTS = ["331d76a5307b", "a525885bfa96", "86d3ff807f1f"]          # GRU H=16 d=8 relu, seeds 0, 1, 3


class FixedModule(torch.nn.Module):
    """The bit-exact integer GRU as a module mapping float traces (B, T) to float rates (B, T)."""

    def __init__(self, fx):
        super().__init__()
        self.fx = fx

    def forward(self, x):
        y = self.fx.out_float(self.fx.run(x.detach().cpu().numpy().astype(np.float64)))
        return torch.from_numpy(np.asarray(y, np.float32))


def deployed():
    ck = torch.load(os.path.join(CK3, "S0_s0.pt"), map_location="cpu", weights_only=False)
    m = SpecGRU(ck["H"], D=ck["D"], out=ck["out"], rank=ck["rank"], cond=ck["cond"])
    m.load_state_dict(ck["state"])
    sd, arch = spec_arrays(os.path.join(CK3, "S0_s0.pt"))
    spec = Spec(x=Fmt(16, 6), w=Fmt(12, 3), h=Fmt(12, 2), g=Fmt(12, 1, False), p=Fmt(14, 4), u=Fmt(16, 6), y=Fmt(16, 4, False),
                n_half=512, out=arch["out"])
    fx = FixedGRU(sd, spec)
    golden = np.loadtxt(os.path.join(HERE, "golden", "txt_h16d8relu_w12h12", "h16d8relu_w12h12_payload.txt"), dtype=np.int64)
    assert np.array_equal(payload(fx), golden[0]), "integer model differs from the kernel's bank 0 payload"
    return m.eval(), FixedModule(fx).eval(), arch


def main():
    t0 = time.time()
    store = load(("test",), device="cpu")
    res = {"split": "test", "n_recordings": len(store.recs)}
    m, fxm, arch = deployed()
    kind, delay = arch.get("kind", "gauss"), arch.get("delay", 8)
    print("deployed model: H %d, %s, delay %d, target %s; payload check passed" % (arch["H"], arch["out"], delay, kind), flush=True)
    with torch.no_grad():
        res["deployed_float"] = evaluate(m, store, kind, delay)
        print("deployed float  score %.4f  native %.4f" % (res["deployed_float"]["score"], res["deployed_float"]["native"]["median_r"]), flush=True)
        res["deployed_fixed"] = evaluate(fxm, store, kind, delay)
        print("deployed fixed  score %.4f  native %.4f" % (res["deployed_fixed"]["score"], res["deployed_fixed"]["native"]["median_r"]), flush=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        store_d = load(("test",), device=dev)
        for tag in FINALISTS:
            mm, c = make(os.path.join(CK2, tag + ".pt"), dev)
            res["finalist_" + tag] = dict(seed=c["seed"], **evaluate(mm, store_d, c["kind"], c["delay"]))
            print("finalist %s seed %d score %.4f" % (tag, c["seed"], res["finalist_" + tag]["score"]), flush=True)
        p = os.path.join(CK2, CNN_REF)
        c = torch.load(p, map_location="cpu", weights_only=False)["cfg"]
        assert c["family"] == "cnn" and c["kind"] == "gauss", "CNN_REF is not the Gaussian-target CNN reference"
        mm, c = make(p, dev)
        res["cnn"] = dict(file=CNN_REF, seed=c["seed"], delay=c["delay"], **evaluate(mm, store_d, c["kind"], c["delay"]))
        print("cnn %s score %.4f" % (CNN_REF, res["cnn"]["score"]), flush=True)
    res["seconds"] = round(time.time() - t0)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote %s in %d s" % (OUT, res["seconds"]))


if __name__ == "__main__":
    main()
