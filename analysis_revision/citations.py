"""R1.5: why is section-citation accuracy low? Uses the repo's own matching (section/rule number; sub-clauses
ignored). Adds: error taxonomy, a 'related provision' match (Act section <-> the Rule that implements it, and
the consent family), and a common-subset comparison that removes the selection effect between configurations."""
import os
import collections, json, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, OUTDIR, load

def nums(s):
    return {(m.group(1)[0].lower(), int(m.group(2))) for m in re.finditer(r"(section|rule)\s*(\d+)", str(s or ""), re.I)}
# provision clusters (to be confirmed by a legal annotator): Act section <-> implementing Rule
CLUSTERS=[{("s",4),("s",5),("s",6),("s",7),("r",3),("r",4)},          # lawful processing, notice, consent, legitimate uses
          {("s",8),("r",6),("r",7),("r",8)},                          # fiduciary duties, security, breach, retention/erasure
          {("s",9),("r",10),("r",11),("r",12)},                       # children / persons with disability
          {("s",10),("r",13)} ,                                       # SDF obligations
          {("s",11),("s",12),("s",13),("s",14),("r",14)},             # data principal rights, grievance
          {("s",15)},{("s",16),("r",15)},{("s",17)}]
def related(p,g):
    return any(p&c and g&c for c in CLUSTERS)
def classify(p,g):
    if not p: return "no provision cited"
    if p&g: return "exact"
    if related(p,g): return "related provision"
    if all(k!=gk for k,_ in p for gk,_ in g): return "Act/Rules confusion, unrelated"
    if any(k=="s" and n>44 for k,n in p) or any(k=="r" and n>23 for k,n in p): return "non-existent provision"
    return "unrelated provision"

out={}
for m,name in MODELS.items():
    R=load(m); res={}
    det={}
    for cfg in "ABC":
        rows=[]
        for r in R:
            if cfg=="A" and r["kind"]=="A" and r["label"]=="violating" and r["pred_A"]:
                rows.append(((r["case_id"],r["run"],None),nums((r["A"] or {}).get("dpdp_section")),nums(r["gold_section"])))
            if cfg in "BC" and r["kind"]=="BC" and r["label"]=="violating" and r[f"pred_{cfg}"]:
                rows.append(((r["case_id"],r["run"],r["temperature"]),nums((r[cfg] or {}).get("dpdp_section")),nums(r["gold_section"])))
        det[cfg]=rows
        cnt=collections.Counter(classify(p,g) for _,p,g in rows)
        n=len(rows)
        res[cfg]={"n_detected":n,**{k:v/n for k,v in cnt.items()},
                  "exact_or_related":(cnt["exact"]+cnt["related provision"])/n,
                  "top_cited":collections.Counter(f"{k.upper()}{v}" for _,p,_ in rows for k,v in p).most_common(5)}
    # common subset: case ids detected in A, B and C at least once -> compare per-case exact rates
    ids=[{k[0] for k,_,_ in det[c]} for c in "ABC"]; common=set.intersection(*ids)
    res["common_subset"]={c:(sum(bool(p&g) for k,p,g in det[c] if k[0] in common)/max(1,sum(k[0] in common for k,_,_ in det[c]))) for c in "ABC"}
    res["common_subset"]["n_cases"]=len(common)
    out[m]=res
    print(f"\n{name}")
    for c in "ABC":
        v=res[c]; print(f"  {c}: n={v['n_detected']:<5} exact={v.get('exact',0):.3f} related={v.get('related provision',0):.3f} "
                        f"exact+related={v['exact_or_related']:.3f} none={v.get('no provision cited',0):.3f} "
                        f"Act/Rule-confusion={v.get('Act/Rules confusion, unrelated',0):.3f} unrelated={v.get('unrelated provision',0):.3f} "
                        f"nonexistent={v.get('non-existent provision',0):.3f} | top {v['top_cited']}")
    print("  common subset exact:",{k:round(v,3) for k,v in res['common_subset'].items()})
json.dump(out,open(os.path.join(OUTDIR, "citations.json"),"w"),indent=1,default=str)
