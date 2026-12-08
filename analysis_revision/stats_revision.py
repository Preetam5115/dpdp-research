"""R1.3: significance tests that respect the repeated evaluation of the same 200 cases.

Tests per model and pair (A->B, B->C):
  1. Original pooled exact McNemar (reproduced, for comparison).
  2. Case-level sign-flip permutation test on the pooled dF1: for each case, the two configurations'
     predictions are swapped together across all of that case's runs/temperatures with prob. 1/2.
     The case is the unit of exchange, so repeated rows of one case are never treated as independent.
  3. Wilcoxon signed-rank test on per-case mean correctness (one value per case, n <= 200).
  4. Logistic GEE (correct ~ configuration), clustered by case, exchangeable working correlation,
     robust (sandwich) standard errors.
  5. Exact McNemar within each temperature x run stratum (each case appears once per stratum),
     Holm-corrected across strata.
"""
import os
import json
import math
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, PILOT, paired_rows  # noqa: E402

N_PERM = 20000
RNG = np.random.default_rng(20261201)


def mcnemar_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def f1_counts(y, p):
    tp = (y & p).sum(axis=-1); fp = (~y & p).sum(axis=-1); fn = (y & ~p).sum(axis=-1)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def perm_test(df, c1, c2):
    d = df.dropna(subset=[c1, c2]).reset_index(drop=True)
    y = d["y"].to_numpy(bool)
    p1 = d[c1].to_numpy(bool); p2 = d[c2].to_numpy(bool)
    obs = f1_counts(y, p2) - f1_counts(y, p1)
    codes, uniq = pd.factorize(d["case_id"])
    flips = RNG.integers(0, 2, size=(N_PERM, len(uniq))).astype(bool)[:, codes]  # per-case swap
    q1 = np.where(flips, p2, p1); q2 = np.where(flips, p1, p2)
    null = f1_counts(y[None, :], q2) - f1_counts(y[None, :], q1)
    p = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (N_PERM + 1)
    return float(obs), float(p), len(uniq)


def wilcoxon_case(df, c1, c2):
    d = df.dropna(subset=[c1, c2]).copy()
    d["k1"] = d[c1].astype(bool) == d["y"]; d["k2"] = d[c2].astype(bool) == d["y"]
    g = d.groupby("case_id")[["k1", "k2"]].mean()
    diff = g["k2"] - g["k1"]
    nz = int((diff != 0).sum())
    res = stats.wilcoxon(g["k2"], g["k1"], zero_method="wilcox")
    d = diff[diff != 0].to_numpy()
    ranks = stats.rankdata(np.abs(d))
    w_plus, w_minus = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    n_r = len(d)
    mu, sd = n_r * (n_r + 1) / 4, np.sqrt(n_r * (n_r + 1) * (2 * n_r + 1) / 24)
    return {"n_cases": len(g), "n_cases_changed": nz, "cases_worse": int((diff < 0).sum()),
            "cases_better": int((diff > 0).sum()), "mean_acc_1": float(g["k1"].mean()),
            "mean_acc_2": float(g["k2"].mean()), "p": float(res.pvalue),
            "W_plus": w_plus, "W_minus": w_minus, "z": float((w_plus - mu) / sd),
            "rank_biserial_r": float((w_plus - w_minus) / (w_plus + w_minus))}


def gee(df, c1, c2):
    d = df.dropna(subset=[c1, c2])
    long = pd.concat([
        pd.DataFrame({"case_id": d["case_id"], "second": 0, "correct": (d[c1].astype(bool) == d["y"]).astype(int)}),
        pd.DataFrame({"case_id": d["case_id"], "second": 1, "correct": (d[c2].astype(bool) == d["y"]).astype(int)}),
    ]).sort_values("case_id")
    X = sm.add_constant(long[["second"]].astype(float))
    m = sm.GEE(long["correct"], X, groups=long["case_id"], family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
    b, se = m.params["second"], m.bse["second"]
    return {"odds_ratio": float(np.exp(b)), "or_ci": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
            "p": float(m.pvalues["second"]), "within_case_correlation_rho": float(m.cov_struct.dep_params)}


def strata(df, c1, c2):
    out = []
    for (t, r), g in df.dropna(subset=[c1, c2]).groupby(["temperature", "run"]):
        k1 = g[c1].astype(bool) == g["y"]; k2 = g[c2].astype(bool) == g["y"]
        b, c = int((k1 & ~k2).sum()), int((k2 & ~k1).sum())
        out.append({"temperature": t, "run": r, "n": len(g), "first_only": b, "second_only": c,
                    "p": mcnemar_exact(b, c)})
    adj = multipletests([s["p"] for s in out], method="holm")[1]
    for s, a in zip(out, adj):
        s["p_holm"] = float(a)
    return out


def pooled_mcnemar(df, c1, c2):
    d = df.dropna(subset=[c1, c2])
    k1 = d[c1].astype(bool) == d["y"]; k2 = d[c2].astype(bool) == d["y"]
    b, c = int((k1 & ~k2).sum()), int((k2 & ~k1).sum())
    return {"first_only": b, "second_only": c, "p": mcnemar_exact(b, c)}


def main():
    out = {}
    for tag, excl in (("all", frozenset()), ("no_pilot", PILOT)):
        for m in MODELS:
            df = paired_rows(m, excl)
            for c1, c2 in (("A", "B"), ("B", "C")):
                obs, p_perm, ncase = perm_test(df, c1, c2)
                st = strata(df, c1, c2)
                out[f"{m}/{tag}/{c1}->{c2}"] = {
                    "dF1": obs, "n_rows": int(len(df.dropna(subset=[c1, c2]))), "n_cases": ncase,
                    "pooled_mcnemar_ORIGINAL": pooled_mcnemar(df, c1, c2),
                    "case_permutation_p": p_perm,
                    "wilcoxon_per_case": wilcoxon_case(df, c1, c2),
                    "gee_clustered": gee(df, c1, c2),
                    "strata_mcnemar": st,
                    "strata_significant_holm_0.05": f"{sum(s['p_holm'] < 0.05 for s in st)}/{len(st)}",
                    "strata_same_direction": f"{sum(s['first_only'] > s['second_only'] for s in st)}/{len(st)}",
                }
    with open(os.path.join(OUTDIR, "stats_revision.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        if "/all/" not in k:
            continue
        w, g, pm = v["wilcoxon_per_case"], v["gee_clustered"], v["pooled_mcnemar_ORIGINAL"]
        print(f"{k:<22} dF1={v['dF1']:+.3f} | orig McNemar {pm['first_only']}/{pm['second_only']} p={pm['p']:.1e}"
              f" | perm p={v['case_permutation_p']:.1e} | Wilcoxon p={w['p']:.1e} (worse {w['cases_worse']}, better {w['cases_better']})"
              f" | GEE OR={g['odds_ratio']:.2f} [{g['or_ci'][0]:.2f},{g['or_ci'][1]:.2f}] p={g['p']:.1e}"
              f" | strata sig {v['strata_significant_holm_0.05']}, same dir {v['strata_same_direction']}")
    print("\nno-pilot:")
    for k, v in out.items():
        if "/no_pilot/" in k:
            print(f"{k:<27} dF1={v['dF1']:+.3f} perm p={v['case_permutation_p']:.1e} Wilcoxon p={v['wilcoxon_per_case']['p']:.1e} GEE p={v['gee_clustered']['p']:.1e}")


if __name__ == "__main__":
    main()
