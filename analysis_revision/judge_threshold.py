"""R1.4 (no new runs): alternative Judge decision rules applied post hoc to logged verdicts.
  - confidence gate k: the Judge's verdict replaces the Compliance Agent's only if confidence >= k
  - escalate-only: Judge may turn 'compliant' into 'violating' but never clear a flag
  - clear-only: Judge may only clear flags
Also: is confidence informative? Compare confidence of correct vs incorrect overturns (AUROC)."""
import os
import json, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, paired_rows

def metr(y, p):
    tp=(y&p).sum(); fp=(~y&p).sum(); fn=(y&~p).sum(); tn=(~y&~p).sum()
    return dict(f1=2*tp/(2*tp+fp+fn) if tp else 0.0, recall=tp/(tp+fn), fpr=fp/(fp+tn))

out={}
for m,name in MODELS.items():
    d=paired_rows(m).dropna(subset=["B","C"]).copy()
    y=d.y.to_numpy(bool); B=d.B.to_numpy(bool); C=d.C.to_numpy(bool); conf=d.conf.fillna(-1).to_numpy()
    res={"B (no judge)":metr(y,B),"C (judge, as in paper)":metr(y,C)}
    for k in range(4,11):
        res[f"gate conf>={k}"]=metr(y, np.where(conf>=k, C, B))
    res["escalate-only"]=metr(y, B|C)
    res["clear-only"]=metr(y, B&C)
    ov=B!=C; good=ov&(C==y); bad=ov&(C!=y)
    u=mannwhitneyu(conf[good],conf[bad]) if good.sum() and bad.sum() else None
    auroc = u.statistic/(good.sum()*bad.sum()) if u else float("nan")
    calib={"overturns":int(ov.sum()),"correct_overturns":int(good.sum()),"wrong_overturns":int(bad.sum()),
           "mean_conf_correct":float(conf[good].mean()),"mean_conf_wrong":float(conf[bad].mean()),
           "auroc_conf_separates_correct_from_wrong_overturns":float(auroc),
           "share_overturns_conf>=8":float((conf[ov]>=8).mean())}
    out[m]={"rules":res,"overturn_confidence":calib}
    print(f"\n{name}  overturns {calib['overturns']} (correct {calib['correct_overturns']}, wrong {calib['wrong_overturns']}); "
          f"mean conf correct {calib['mean_conf_correct']:.2f} vs wrong {calib['mean_conf_wrong']:.2f}; AUROC {auroc:.2f}")
    for k,v in res.items(): print(f"   {k:<24} F1={v['f1']:.3f} recall={v['recall']:.3f} FPR={v['fpr']:.3f}")
json.dump(out,open(os.path.join(OUTDIR, "judge_rules.json"),"w"),indent=1)
