"""R1.2: re-score the 90-item audit sample under two definitions of the rewrite's true label.
  lenient (practice-based): rewrite keeps the original label if Q3 = Same; if Different, use Q2; Unsure -> dropped
  strict  (text-based):     rewrite label = Q2 (rewrite read on its own); Uncertain -> dropped
Stratum weights (population / sample size) re-weight the sample to all rewrites of each model.
Run once per label source (author sheet, second sheet)."""
import os
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, REPO, paired_rows
key=pd.read_csv(os.path.join(REPO, "audits", "expert_audit", "sample_key.csv"))
SRC={"expert": os.path.join(REPO, "audits", "expert_audit", "expert_annotator_labels.xlsx")}
L={"Violating":True,"Compliant":False}
def wf1(y,p,w):
    tp=(w*(y&p)).sum(); fp=(w*(~y&p)).sum(); fn=(w*(y&~p)).sum()
    return 2*tp/(2*tp+fp+fn) if tp else 0.0
rng=np.random.default_rng(5); out={}
for src,path in SRC.items():
    s=pd.read_excel(path,sheet_name="Items",skiprows=[1]).rename(columns={"Item":"item","Q1 Original":"q1","Q2 Rewrite on its own":"q2","Q3 Same practice?":"q3"})
    k=key.merge(s[["item","q1","q2","q3"]],on="item")
    k["w"]=k.stratum_population_size/k.groupby(["model","stratum"]).item.transform("size")
    k["y_orig"]=k.original_label=="violating"
    k["y_len"]=np.where(k.q3=="Same",k.y_orig,k.q2.map(L)); k.loc[(k.q3=="Unsure")|((k.q3=="Different")&(k.q2=="Uncertain")),"y_len"]=np.nan
    k["y_str"]=k.q2.map(L)
    print(f"\n=== labels from {src} sheet")
    for m,name in MODELS.items():
        rows=paired_rows(m).dropna(subset=["A","B","C"])
        g=k[k.model==m].merge(rows[["case_id","temperature","run","A","B","C"]],on=["case_id","temperature","run"])
        res={}
        chg_len=np.average((g.q3=="Different"),weights=g.w); chg_str=np.average(g.y_str.ne(g.y_orig)|g.y_str.isna(),weights=g.w)
        for lab in ("y_orig","y_len","y_str"):
            h=g.dropna(subset=[lab]); y=h[lab].astype(bool).to_numpy(); w=h.w.to_numpy()
            B=h.B.astype(bool).to_numpy(); C=h.C.astype(bool).to_numpy()
            est=wf1(y,C,w)-wf1(y,B,w); bs=[]
            rng=np.random.default_rng([list(MODELS).index(m), ("y_orig","y_len","y_str").index(lab), 2026])  # fixed seed per cell
            for _ in range(2000):
                ii=rng.integers(0,len(h),len(h)); bs.append(wf1(y[ii],C[ii],w[ii])-wf1(y[ii],B[ii],w[ii]))
            res[lab]=dict(n=len(h),dBC=est,ci=list(np.percentile(bs,[2.5,97.5])),f1B=wf1(y,B,w),f1C=wf1(y,C,w))
        out[f"{src}/{m}"]=dict(rate_practice_changed=chg_len,rate_text_label_differs_or_uncertain=chg_str,**res)
        print(f" {name:<13} practice changed {chg_len:.0%} | text label differs/uncertain {chg_str:.0%}")
        for lab,nm in (("y_orig","original labels"),("y_len","lenient"),("y_str","strict")):
            r=res[lab]; print(f"     {nm:<16} n={r['n']:<3} F1 B {r['f1B']:.3f} C {r['f1C']:.3f}  B->C {r['dBC']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]")
json.dump(out,open(os.path.join(OUTDIR, "audit2_rescore.json"),"w"),indent=1,default=float)
