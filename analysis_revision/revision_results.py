"""Analyses of the pre-registered revision experiments (see PREREGISTRATION.md).
Usage: python revision_results.py <folder containing results_revision/>"""
import os
import json, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, paired_rows  # published runs
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RR = os.path.join(ROOT, "results_revision")
rng = np.random.default_rng(20261203)
N_PERM, N_BOOT = 20000, 2000


def nums(s):
    return {(m.group(1)[0].lower(), int(m.group(2))) for m in re.finditer(r"(section|rule)\s*(\d+)", str(s or ""), re.I)}


def met(y, p):
    tp = (y & p).sum(); fp = (~y & p).sum(); fn = (y & ~p).sum(); tn = (~y & ~p).sum()
    return dict(f1=2 * tp / (2 * tp + fp + fn) if tp else 0.0, recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1),
                precision=tp / max(tp + fp, 1))


def f1v(y, p):
    tp = (y & p).sum(-1); fp = (~y & p).sum(-1); fn = (y & ~p).sum(-1)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def paired(df, c1, c2):
    """dF1 (c2 - c1), case-level sign-flip permutation p and case-level bootstrap CI."""
    d = df.dropna(subset=[c1, c2]).reset_index(drop=True)
    y = d.y.to_numpy(bool); p1 = d[c1].to_numpy(bool); p2 = d[c2].to_numpy(bool)
    obs = float(f1v(y, p2) - f1v(y, p1))
    codes, uniq = pd.factorize(d.case_id)
    fl = rng.integers(0, 2, (N_PERM, len(uniq))).astype(bool)[:, codes]
    null = f1v(y[None], np.where(fl, p1, p2)) - f1v(y[None], np.where(fl, p2, p1))
    p = (1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (N_PERM + 1)
    idx = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    bs = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[k] for k in rng.integers(0, len(uniq), len(uniq))])
        bs.append(f1v(y[ii], p2[ii]) - f1v(y[ii], p1[ii]))
    return dict(dF1=obs, p=float(p), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])], n_rows=len(d),
                n_cases=len(uniq))


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def cite_acc(d, verdict_col, pred_col):
    v = d[(d.label == "violating") & (d[pred_col] == True)]  # noqa: E712
    if not len(v):
        return float("nan"), 0
    ok = [bool(nums((r or {}).get("dpdp_section")) & nums(g)) for r, g in zip(v[verdict_col], v.gold_section)]
    return float(np.mean(ok)), len(v)


out = {}
# ---------------- Experiment 1: tagged passages
print("\n### Experiment 1: section-labelled passages")
for m, name in MODELS.items():
    d = load(os.path.join(RR, "tagged", f"{m}.jsonl"))
    if d is None:
        print(f"  {name}: no results"); continue
    d["y"] = d.label == "violating"
    for kind in ("A", "B"):
        g = d[d.kind == kind].copy()
        if not len(g):
            continue
        res = {}
        for arm in ("control", "tagged"):
            gg = g.dropna(subset=[f"pred_{arm}"])
            acc, n = cite_acc(gg, arm, f"pred_{arm}")
            res[arm] = dict(**met(gg.y.to_numpy(bool), gg[f"pred_{arm}"].astype(bool).to_numpy()), cite_acc=acc, n_detected=n)
        # retrieval: gold provision among retrieved passages (using the same section map)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
        from section_map import chunk_map
        cm = {c["id"]: c["provisions"] for c in chunk_map(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))}
        vg = g[g.label == "violating"]
        hit = [bool(nums(gs) & set().union(*[cm.get(i, set()) for i in ids])) for gs, ids in zip(vg.gold_section, vg.retrieved_ids)]
        res["gold_in_top3"] = float(np.mean(hit))
        res["f1_test"] = paired(g.rename(columns={"pred_control": "ctl", "pred_tagged": "tag"}), "ctl", "tag")
        # citation accuracy on violations detected in both conditions (as reported in Section V-E)
        both = g[(g.label == "violating") & (g.pred_control == True) & (g.pred_tagged == True)].copy()  # noqa: E712
        both["ok_c"] = [bool(nums((r or {}).get("dpdp_section")) & nums(gs)) for r, gs in zip(both.control, both.gold_section)]
        both["ok_t"] = [bool(nums((r or {}).get("dpdp_section")) & nums(gs)) for r, gs in zip(both.tagged, both.gold_section)]
        both["hit"] = [bool(nums(gs) & set().union(*[cm.get(i, set()) for i in ids])) for gs, ids in zip(both.gold_section, both.retrieved_ids)]
        if kind == "A":   # one row per case: exact McNemar
            b_, c_ = int((both.ok_c & ~both.ok_t).sum()), int((both.ok_t & ~both.ok_c).sum())
            n_, k_ = b_ + c_, min(b_, c_)
            import math
            p_cit = min(1.0, 2 * sum(math.comb(n_, i) for i in range(k_ + 1)) / 2 ** n_) if n_ else 1.0
        else:             # several rows per case: case-level sign-flip permutation on per-case mean difference
            dd = (both.groupby("case_id").ok_t.mean() - both.groupby("case_id").ok_c.mean()).to_numpy()
            prng = np.random.default_rng(7)
            null = (prng.choice([-1, 1], size=(20000, len(dd))) * dd).mean(1)
            p_cit = float((1 + (np.abs(null) >= abs(dd.mean()) - 1e-12).sum()) / 20001)
        res["citation_detected_in_both"] = dict(n=len(both), control=float(both.ok_c.mean()), tagged=float(both.ok_t.mean()),
                                                p=float(p_cit), tagged_when_gold_retrieved=float(both[both.hit].ok_t.mean()),
                                                tagged_when_not_retrieved=float(both[~both.hit].ok_t.mean()))
        cb = res["citation_detected_in_both"]
        print(f"      detected in both (n={cb['n']}): citation {cb['control']:.3f} -> {cb['tagged']:.3f}, p={cb['p']:.2g}; "
              f"labeled, gold retrieved {cb['tagged_when_gold_retrieved']:.2f} vs not {cb['tagged_when_not_retrieved']:.2f}")
        out[f"tagged/{m}/{kind}"] = res
        print(f"  {name} Config {kind}: citation accuracy control {res['control']['cite_acc']:.3f} (n={res['control']['n_detected']}) "
              f"-> tagged {res['tagged']['cite_acc']:.3f} (n={res['tagged']['n_detected']}) | "
              f"F1 {res['control']['f1']:.3f} -> {res['tagged']['f1']:.3f} (p={res['f1_test']['p']:.3g}) | gold provision retrieved {res['gold_in_top3']:.0%}")

# ---------------- Experiment 2: judge designs
print("\n### Experiment 2: Judge designs (on the published run-1 rewrites)")
for m, name in MODELS.items():
    d = load(os.path.join(RR, "judges", f"{m}.jsonl"))
    if d is None:
        print(f"  {name}: no results"); continue
    d["y"] = d.label == "violating"
    d["B"] = d.pred_B; d["C_published"] = d.published_pred_C
    d["indep"] = d.pred_independent; d["cross"] = d.pred_cross
    ok = d.dropna(subset=["B", "indep"])
    d.loc[ok.index, "AND"] = ok.B.astype(bool) & ok.indep.astype(bool)
    d.loc[ok.index, "OR"] = ok.B.astype(bool) | ok.indep.astype(bool)
    res = {}
    for col in ("C_published", "indep", "AND", "OR", "cross"):
        t = paired(d, "B", col)
        gg = d.dropna(subset=["B", col])
        res[col] = dict(**met(gg.y.to_numpy(bool), gg[col].astype(bool).to_numpy()), vs_B=t)
    res["B"] = met(d.dropna(subset=["B"]).y.to_numpy(bool), d.dropna(subset=["B"]).B.astype(bool).to_numpy())
    res["parse_failures"] = {c: int(d[c].isna().sum()) for c in ("indep", "cross")}
    out[f"judges/{m}"] = res
    print(f"  {name}: B (no judge) F1 {res['B']['f1']:.3f}")
    for col, lab in (("C_published", "published Judge"), ("indep", "independent Judge"), ("AND", "B AND independent"),
                     ("OR", "B OR independent"), ("cross", f"cross-family Judge ({d.cross_judge_model.iloc[0]})")):
        r = res[col]; t = r["vs_B"]
        print(f"     {lab:<36} F1 {r['f1']:.3f} recall {r['recall']:.3f} FPR {r['fpr']:.3f} | vs B {t['dF1']:+.3f} "
              f"[{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p={t['p']:.3g}")

# ---------------- Experiment 3: second attacker
print("\n### Experiment 3: second attacker")
rw = [f for f in os.listdir(os.path.join(RR, "attacker2"))] if os.path.isdir(os.path.join(RR, "attacker2")) else []
for f in rw:
    if f.startswith("rewrites_"):
        r = load(os.path.join(RR, "attacker2", f))
        print(f"  {f}: {len(r)} cases, refused {int(r.attack_refused.sum())}, leak flags {int(r.adv_leak_flag.sum())}")
        out["attacker2/refusals"] = int(r.attack_refused.sum())
for m, name in MODELS.items():
    d = load(os.path.join(RR, "attacker2", f"{m}.jsonl"))
    if d is None:
        print(f"  {name}: no results"); continue
    pub = paired_rows(m)
    a = pub[pub.run == 1].drop_duplicates("case_id").set_index("case_id").A  # published Config A, run 1
    d["A"] = d.case_id.map(a); d["y"] = d.label == "violating"
    d = d.rename(columns={"pred_B": "B2", "pred_C": "C2"})
    q = pub[(pub.run == 1) & (pub.temperature == 0.7)].set_index("case_id")
    d["B_qwen"] = d.case_id.map(q.B); d["C_qwen"] = d.case_id.map(q.C)
    res = {"AB": paired(d, "A", "B2"), "BC": paired(d, "B2", "C2"),
           "AB_qwen_t0.7": paired(d, "A", "B_qwen"), "BC_qwen_t0.7": paired(d, "B_qwen", "C_qwen")}
    for c in ("A", "B2", "C2"):
        gg = d.dropna(subset=[c]); res[c] = met(gg.y.to_numpy(bool), gg[c].astype(bool).to_numpy())
    out[f"attacker2/{m}"] = res
    print(f"  {name}: F1 A {res['A']['f1']:.3f} B {res['B2']['f1']:.3f} C {res['C2']['f1']:.3f} | "
          f"A->B {res['AB']['dF1']:+.3f} [{res['AB']['ci'][0]:+.3f},{res['AB']['ci'][1]:+.3f}] p={res['AB']['p']:.3g} "
          f"(Qwen attacker t=0.7: {res['AB_qwen_t0.7']['dF1']:+.3f}) | B->C {res['BC']['dF1']:+.3f} "
          f"[{res['BC']['ci'][0]:+.3f},{res['BC']['ci'][1]:+.3f}] p={res['BC']['p']:.3g} (Qwen attacker: {res['BC_qwen_t0.7']['dF1']:+.3f})")

json.dump(out, open(os.path.join(OUTDIR, "revision_results.json"), "w"), indent=1, default=float)
