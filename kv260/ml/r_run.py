"""Physics and Bayesian run: train the models of a job list (deployed recipe through ml/r_lib.py).

    python ml/r_run.py [--stage A|B] <job> [<job> ...]

Stage B trains on EXC train and stops on EXC validation (the recipe). Stage A trains on the inner training split and
stops on the inner validation split; its models get the prefix "A_". A model that already has a checkpoint is skipped.

Jobs (each = 3 seeds unless noted):
  sep5, sep7        single-delay generalists that did not exist yet
  sep6x             six more d = 6 seeds (3 to 8), for the three seed ensembles of HR1
  h28, h48          one d = 6 model with 28 / 48 hidden units (HR2)
  base8, base4      the recipe at d = 8 / d = 4 in this harness (comparators; base8 also checks the harness against S0)
  const8, mix8      d = 8 trained with constant noise (rho = 1) / the half-and-half mixture (rho = 0.5)  (HR4a, HR4b)
  diff8             d = 8 with first and second differences as extra inputs (R3c)
  rec8f_<w>, rec8g_<w>   d = 8 with the reconstruction loss at weight <w>, family amplitude fixed / free gain (R3b)
  bay4, bay8        d = 4 / d = 8 with the smoother's estimate as a second input (R4)
  prep4, prep8      control for R4: one input, trained on the same 16 prepared noise realisations
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402


def jobs(name):
    s3 = (0, 1, 2)
    if name in ("sep5", "sep7"):
        return [("%s_s%d" % (name, s), dict(delay=int(name[3:]), seed=s)) for s in s3]
    if name == "sep6x":
        return [("sep6_s%d" % s, dict(delay=6, seed=s)) for s in range(3, 9)]
    if name in ("h28", "h48"):
        return [("%sd6_s%d" % (name, s), dict(delay=6, seed=s, H=int(name[1:]))) for s in s3]
    if name in ("base8", "base4"):
        return [("%s_s%d" % (name, s), dict(delay=int(name[4:]), seed=s)) for s in s3]
    if name in ("const8", "mix8"):
        return [("%s_s%d" % (name, s), dict(delay=8, seed=s, rho=1.0 if name == "const8" else 0.5)) for s in s3]
    if name == "diff8":
        return [("diff8_s%d" % s, dict(delay=8, seed=s, feat="diff")) for s in s3]
    if name.startswith("rec8f_") or name.startswith("rec8g_"):
        w = float(name[6:])
        return [("%s_s%d" % (name, s), dict(delay=8, seed=s, aux="recon_" + ("gain" if name[4] == "g" else "fixed"), aux_w=w)) for s in s3]
    if name in ("bay4", "bay8"):
        return [("%s_s%d" % (name, s), dict(delay=int(name[3:]), seed=s, feat="bayes")) for s in s3]
    if name in ("prep4", "prep8"):
        return [("%s_s%d" % (name, s), dict(delay=int(name[4:]), seed=s, feat="prep")) for s in s3]
    raise SystemExit("unknown job " + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--stage", default="B", choices=("A", "B"))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    train, val = R.stores(a.stage)
    print("stage %s: train %d recordings / %d groups, stop on %d recordings / %d groups"
          % (a.stage, len(train.recs), len({r.group for r in train.recs}), len(val.recs), len({r.group for r in val.recs})), flush=True)
    t0 = time.time()
    bayes_hooks = {}
    for j in a.jobs:
        for name, cfg in jobs(j):
            if a.seeds is not None and cfg["seed"] not in a.seeds:
                continue
            name = ("A_" if a.stage == "A" else "") + name
            path = os.path.join(R.CK, name + ".pt")
            if os.path.exists(path):
                print("%s exists" % name, flush=True)
                continue
            cfg = dict(cfg)
            if str(cfg.get("aux", "")).startswith("recon_"):
                import r3_physics
                cfg["aux"] = r3_physics.Recon(train, cfg["aux"][6:])
            if cfg.get("feat") == "prep":
                import r4_bayes_input
                cfg.pop("feat")
                cfg.update(r4_bayes_input.hooks(cfg["delay"], a.stage, train, val, x_only=True))
            if cfg.get("feat") == "bayes":
                import r4_bayes_input
                cfg.pop("feat")
                if cfg["delay"] not in bayes_hooks:
                    bayes_hooks[cfg["delay"]] = r4_bayes_input.hooks(cfg["delay"], a.stage, train, val)
                cfg.update(bayes_hooks[cfg["delay"]])
            t1 = time.time()
            m, info = R.train_r(cfg, train, val)
            R.save(m, cfg, info, path)
            print("%s trained: %d it, score %.4f, restarts %d, aux %.4f (%.0f s, total %.0f s)"
                  % (name, info["iters"], info["best_score"], info["restarts"], info["last_aux"], time.time() - t1, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
