"""R1.2: how much could label-changing rewrites move the A->B and B->C differences?
A rewrite whose legal status changed is re-scored with the flipped label for B and C (A is scored on the
original text, whose label is unchanged). Rates come from the audit (Table VI), per original label:
  point:        'changed' only          violating 2/30, compliant 2/20
  pessimistic:  'changed' + 'uncertain' violating 4/30, compliant 3/20
  upper-95%:    Clopper-Pearson upper bound of the pessimistic rate
Placement of the flipped rows:
  random       - independent of the system's verdicts (mean of 1000 draws)
  audit-like   - only rows where the Judge overturned the Compliance Agent (true of all 7 audited cases)
  worst-case   - rows chosen to shrink the reported effect as much as possible"""
import os
import json, sys
import numpy as np
from scipy.stats import beta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, paired_rows

def f1(y, p):
    tp=(y&p).sum(); fp=(~y&p).sum(); fn=(y&~p).sum()
    return 2*tp/(2*tp+fp+fn) if tp else 0.0
def cp_upper(k,n): return beta.ppf(0.975,k+1,n-k)
RATES={"point":{True:2/30,False:2/20},"pessimistic":{True:4/30,False:3/20},
       "upper95":{True:cp_upper(4,30),False:cp_upper(3,20)}}
rng=np.random.default_rng(7)

def deltas(y,A,B,C,flip):
    yb=y^flip
    return f1(yb,B)-f1(y,A), f1(yb,C)-f1(yb,B)

out={}
for m,name in MODELS.items():
    d=paired_rows(m).dropna(subset=["A","B","C"])
    y=d.y.to_numpy(bool); A=d.A.to_numpy(bool); B=d.B.to_numpy(bool); C=d.C.to_numpy(bool)
    base=deltas(y,A,B,C,np.zeros_like(y))
    res={"reported":base}
    for rn,rate in RATES.items():
        # random
        sims=[]
        for _ in range(1000):
            flip=np.zeros_like(y)
            for cls in (True,False):
                idx=np.flatnonzero(y==cls); k=int(round(rate[cls]*len(idx)))
                flip[rng.choice(idx,k,replace=False)]=True
            sims.append(deltas(y,A,B,C,flip))
        res[f"{rn}/random"]=tuple(np.mean(sims,axis=0))
        # audit-like: only overturned rows
        sims=[]
        for _ in range(1000):
            flip=np.zeros_like(y)
            for cls in (True,False):
                idx=np.flatnonzero((y==cls)&(B!=C)); k=min(len(idx),int(round(rate[cls]*(y==cls).sum())))
                flip[rng.choice(idx,k,replace=False)]=True
            sims.append(deltas(y,A,B,C,flip))
        res[f"{rn}/audit-like"]=tuple(np.mean(sims,axis=0))
        # worst case for A->B: flip rows where B is wrong (makes B right)
        flip=np.zeros_like(y)
        for cls in (True,False):
            idx=np.flatnonzero((y==cls)&(B!=y)); k=min(len(idx),int(round(rate[cls]*(y==cls).sum())))
            flip[idx[:k]]=True
        ab_worst=deltas(y,A,B,C,flip)[0]
        # worst case for B->C: flip rows where B right and C wrong (Judge becomes right)
        flip=np.zeros_like(y)
        for cls in (True,False):
            idx=np.flatnonzero((y==cls)&(B==y)&(C!=y)); k=min(len(idx),int(round(rate[cls]*(y==cls).sum())))
            flip[idx[:k]]=True
        bc_worst=deltas(y,A,B,C,flip)[1]
        res[f"{rn}/worst-case"]=(ab_worst,bc_worst)
    out[m]=res
    print(f"\n{name}{'':<14}dF1 A->B   dF1 B->C")
    for k,(ab,bc) in res.items(): print(f"  {k:<26}{ab:+.3f}     {bc:+.3f}")
json.dump({m:{k:list(map(float,v)) for k,v in r.items()} for m,r in out.items()},open(os.path.join(OUTDIR, "label_sensitivity.json"),"w"),indent=1)
print({k:{c:round(float(v),3) for c,v in r.items()} for k,r in RATES.items()})
