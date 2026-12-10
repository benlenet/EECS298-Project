"""Phase E3 summary and gate HE3 (protocol: ml/e3_disagree.py docstring).

Per ensemble type (delays, groups, ncl_l1 / l3 / l10: mean over seeds 0-2 of the instance AUROCs; seeds: one instance)
and measure, on each set: AUROC at native noise and averaged over the five levels. HE3 passes if a non-seed type reaches
>= 0.75 for frames (frame_sd) or neurons (neuron_count_cv) on the external pooled set (native or averaged) and beats the
seed ensemble by >= 0.05 on the same measure and condition.
-> results/e3_summary.csv, results/e3_gate.csv, printed
"""
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def main():
    d = pd.read_csv(os.path.join(RES, "e3_auroc.csv"))
    d = d[d.target.isin(["deployed", "deployed_absbias"])]
    d["type"] = d.ensemble.str.replace(r"_s\d$", "", regex=True)
    lv = d.groupby(["type", "set", "measure", "level"]).agg(auroc=("auroc", "mean"), lo=("lo", "mean"), hi=("hi", "mean"),
                                                            spearman=("spearman", "mean"), latency_ms=("latency_ms", "first"),
                                                            instances=("ensemble", "nunique")).reset_index()
    avg = lv.groupby(["type", "set", "measure"]).agg(auroc=("auroc", "mean"), spearman=("spearman", "mean"),
                                                     latency_ms=("latency_ms", "first"), instances=("instances", "max")).reset_index()
    avg["level"] = "avg"
    s = pd.concat([lv, avg], ignore_index=True)
    s.to_csv(os.path.join(RES, "e3_summary.csv"), index=False)
    rows = []
    for meas in ("frame_sd", "frame_range", "window333ms_sd", "window1000ms_sd", "neuron_count_cv"):
        for cond in ("native", "avg"):
            x = s[(s.set == "external") & (s.measure == meas) & (s.level == cond)].set_index("type")
            if "seeds" not in x.index:
                continue
            ref = float(x.loc["seeds", "auroc"])
            for t in x.index:
                if t == "seeds":
                    continue
                a = float(x.loc[t, "auroc"])
                ok = a >= 0.75 and a - ref >= 0.05 and meas in ("frame_sd", "neuron_count_cv")
                rows.append(dict(measure=meas, level=cond, ensemble=t, auroc=round(a, 4), seeds=round(ref, 4), margin=round(a - ref, 4),
                                 latency_ms=x.loc[t, "latency_ms"], gate_measure=int(meas in ("frame_sd", "neuron_count_cv")), passes=int(ok)))
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(RES, "e3_gate.csv"), index=False)
    pd.set_option("display.width", 220)
    print(g.to_string(index=False))
    print("HE3:", "PASS" if g.passes.any() else "FAIL")
    piv = s[(s.level.isin(["native", "avg"])) & (s.measure.isin(["frame_sd", "neuron_count_cv"]))].pivot_table(
        index=["type"], columns=["set", "measure", "level"], values="auroc").round(3)
    print(piv.to_string())


if __name__ == "__main__":
    main()
