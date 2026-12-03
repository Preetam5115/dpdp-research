"""R1.6: results by dataset block. TC001-100 generic synthetic; TC101-151 company-grounded (written from the
five companies' compliance points); TC152-200 synthetic fictional companies."""
import os
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, paired_rows
def blk(c):
    n=int(c[2:]); return "1 generic (TC001-100)" if n<=100 else ("2 company-grounded (TC101-151)" if n<=151 else "3 fictional companies (TC152-200)")
def met(y,p):
    tp=(y&p).sum(); fp=(~y&p).sum(); fn=(y&~p).sum(); tn=(~y&~p).sum()
    return dict(f1=2*tp/(2*tp+fp+fn) if tp else 0.0, recall=tp/(tp+fn), fpr=fp/(fp+tn))
rng=np.random.default_rng(3); out={}
for m,name in MODELS.items():
    d=paired_rows(m).dropna(subset=["A","B","C"]); d["block"]=d.case_id.map(blk)
    print(f"\n{name}")
    for b,g in sorted(d.groupby("block")):
        y=g.y.to_numpy(bool); r={c:met(y,g[c].to_numpy(bool)) for c in "ABC"}
        # case-level bootstrap CI for dF1
        cases=g.case_id.unique(); idx={c:np.flatnonzero(g.case_id.values==c) for c in cases}; bs=[]
        for _ in range(2000):
            ii=np.concatenate([idx[c] for c in rng.choice(cases,len(cases))]); yy=y[ii]
            f=[met(yy,g[c].to_numpy(bool)[ii])["f1"] for c in "ABC"]; bs.append((f[1]-f[0],f[2]-f[1]))
        lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        out[f"{m}/{b}"]=dict(n_cases=len(cases),**{c:r[c] for c in "ABC"},dAB=r["B"]["f1"]-r["A"]["f1"],dBC=r["C"]["f1"]-r["B"]["f1"],
                              dAB_ci=[lo[0],hi[0]],dBC_ci=[lo[1],hi[1]])
        o=out[f"{m}/{b}"]
        print(f"  {b:<34} n={len(cases):<3} F1 A {r['A']['f1']:.3f} B {r['B']['f1']:.3f} C {r['C']['f1']:.3f} | "
              f"A->B {o['dAB']:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]  B->C {o['dBC']:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]")
json.dump(out,open(os.path.join(OUTDIR, "subgroups.json"),"w"),indent=1,default=float)
