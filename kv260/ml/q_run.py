"""d = 5 run: train models (deployed recipe through ml/q_lib.train_q).

    python ml/q_run.py [--stage A|B] [--seeds 0 1 2] <spec> [<spec> ...]

spec = <model>[:key=value]...
  model   g<H> (one GRU layer, H units), gg<H> (two GRU layers of H units), tcn<c> (dilated causal CNN, c channels)
  d=<k>   output delay in frames (default 5)
  lr=<x>  learning rate (default the recipe's 5e-3)
  hi=1    Q4 weighted: chunks at noise level >= 6 count twice
  spec=1  Q4 specialist: training noise from {6, 8}, stopped on nu 6 and 8
  teach=<name>  Q5: distil from the d = 16 model <name>_s<seed> (alpha 0.5)
Checkpoints: <work>/ckpt/q/<name>_s<seed>.pt, name = <model>d<k>[_lr<x>][_hi][_spec][_t<teacher>]; Stage A adds "A_".
A model that already has a checkpoint is skipped.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q_lib as Q  # noqa: E402
import r_lib as R  # noqa: E402


def parse(spec):
    parts = spec.split(":")
    model, kv = parts[0], dict(p.split("=") for p in parts[1:])
    cfg = dict(delay=int(kv.get("d", 5)))
    if model.startswith("gg"):
        cfg.update(arch="gru2", H=int(model[2:]))
    elif model.startswith("g"):
        cfg.update(arch="gru", H=int(model[1:]))
    elif model.startswith("tcn"):
        cfg.update(arch="tcn", c=int(model[3:]), blocks=7)
    else:
        raise SystemExit("unknown model " + model)
    name = "%sd%d" % (model, cfg["delay"])
    if "lr" in kv:
        cfg["lr"] = float(kv["lr"])
        name += "_lr%s" % kv["lr"]
    if kv.get("hi"):
        cfg["hi_weight"] = (6.0, 2.0)
        name += "_hi"
    if kv.get("spec"):
        cfg["nu_choice"] = (6.0, 8.0)
        cfg["score_levels"] = (6.0, 8.0)
        name += "_spec"
    if kv.get("teach"):
        cfg["teacher_name"] = kv["teach"]
        cfg["alpha"] = 0.5
        name += "_t%s" % kv["teach"]
    return name, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--stage", default="B", choices=("A", "B"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    train, val = R.stores(a.stage)
    print("stage %s: train %d recordings / %d groups, stop on %d recordings / %d groups"
          % (a.stage, len(train.recs), len({r.group for r in train.recs}), len(val.recs), len({r.group for r in val.recs})), flush=True)
    t0 = time.time()
    for spec in a.specs:
        base, cfg0 = parse(spec)
        for s in a.seeds:
            name = ("A_" if a.stage == "A" else "") + "%s_s%d" % (base, s)
            path = os.path.join(Q.CK, name + ".pt")
            if os.path.exists(path):
                print("%s exists" % name, flush=True)
                continue
            cfg = dict(cfg0, seed=s)
            if cfg.get("teacher_name"):
                tp = Q.model_path("%s_s%d" % (cfg["teacher_name"], s))
                import torch
                ck = torch.load(tp, map_location="cpu", weights_only=False)
                cfg["t_delay"] = int(ck["delays"][0])
                cfg["teacher"] = Q.load(tp)[0].cuda().eval()
            t1 = time.time()
            m, info = Q.train_q(cfg, train, val)
            cfg.pop("teacher", None)
            Q.save(m, cfg, info, path)
            print("%s trained: %d it, score %.4f, restarts %d, %d parameters (%.0f s, total %.0f s)"
                  % (name, info["iters"], info["best_score"], info["restarts"], info["n_params"], time.time() - t1, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
