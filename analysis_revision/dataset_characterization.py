"""Coverage and lexical diversity of the 200-case benchmark (Section IV-E).

Coverage: obligation areas, annotated provisions and label balance.
Diversity (lowercased word tokens):
  Self-BLEU-4   mean BLEU-4 of each text against all other texts of the same group [Zhu et al., 2018]; lower = more diverse
  ROUGE-L       F-measure of the longest common subsequence between two texts [Lin, 2004]
                - mean over all pairs in a group
                - nearest neighbour: for each text, the highest ROUGE-L to any other text in the group
  Distinct-n    unique n-grams / all n-grams in a group [Li et al., 2016]; higher = more diverse
  TF-IDF cosine cosine similarity of TF-IDF vectors (word unigrams and bigrams, sublinear tf), fitted on all 200 texts
Self-BLEU and Distinct-n depend on group size, so they are also computed on random subsamples of 49 texts
(the size of the smallest group; 300 draws). Generated cases are also compared with the 51 reference cases.
Significance tests:
  - within- vs between-area similarity: permutation test shuffling area labels over cases (10,000 permutations)
  - nearest-neighbour similarity of the three groups: Kruskal-Wallis test
  - label balance: exact binomial test; independence of label and group: chi-square test
  - evenness of the area distribution: normalized Shannon entropy
"""
import itertools
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUTDIR = os.path.join(HERE, "outputs")
cases = json.load(open(os.path.join(REPO, "data", "test_cases.json"), encoding="utf-8"))
fix = json.load(open(os.path.join(REPO, "data", "gold_section_corrections.json"), encoding="utf-8"))
rng = np.random.default_rng(2026)
SM = SmoothingFunction().method1
RS = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # noqa: E731


def group(cid):
    n = int(cid[2:])
    return "Generic (TC001-100)" if n <= 100 else ("Company-grounded (TC101-151)" if n <= 151 else "Fictional organizations (TC152-200)")


AREA = [  # obligation area <- dataset categories
    ("Consent, notice and withdrawal", ["Consent", "Consent Withdrawal", "Notice", "Consent Manager"]),
    ("Lawful purpose, minimisation and purpose limitation", ["Data Minimisation", "Purpose Limitation", "Lawful Processing", "Sensitive Data", "Sensitive Personal Data", "Exemptions", "State Processing"]),
    ("Security safeguards and processors", ["Security", "Data Processor"]),
    ("Breach notification", ["Breach Notification"]),
    ("Retention and erasure", ["Data Retention"]),
    ("Children's data", ["Children Data", "Children's Data"]),
    ("Rights of Data Principals", ["Data Principal Rights", "Rights of Data Principal", "Nomination Rights", "Transparency", "Response Time"]),
    ("Grievance redressal", ["Grievance Redressal"]),
    ("Significant Data Fiduciaries and governance", ["SDF Obligations", "Governance / Accountability"]),
    ("Sharing, profiling and sector-specific processing", ["Data Sharing", "Data Sharing / Disclosure", "Profiling", "Profiling / Behavioral Advertising", "Automated Decisions", "Healthcare", "Financial", "Employee Data"]),
    ("Cross-border transfer", ["Cross-Border Transfer"]),
    ("Borderline compliant practices", ["Edge Case Compliant"]),
]
cat2area = {c: a for a, cs in AREA for c in cs}
missing = {c["category"] for c in cases} - set(cat2area)
assert not missing, missing

out = {"n_cases": len(cases)}
# ------------------------------------------------------------------ coverage
cov = {}
for a, _ in AREA:
    g = [c for c in cases if cat2area[c["category"]] == a]
    provs = sorted({fix.get(c["id"], c["dpdp_section"]) for c in g if c["type"] == "violating"},
                   key=lambda s: (s[0], int(s.split()[1])))
    cov[a] = {"violating": sum(c["type"] == "violating" for c in g), "compliant": sum(c["type"] == "compliant" for c in g),
              "provisions": provs}
out["coverage"] = cov
allprov = {fix.get(c["id"], c["dpdp_section"]) for c in cases if c["type"] == "violating"}
out["n_categories"] = len({c["category"] for c in cases})
out["n_provisions"] = len(allprov)
out["provisions"] = sorted(allprov, key=lambda s: (s[0], int(s.split()[1])))
out["labels"] = dict(Counter(c["type"] for c in cases))
out["labels_by_group"] = {g: dict(Counter(c["type"] for c in cases if group(c["id"]) == g)) for g in sorted({group(c["id"]) for c in cases})}
out["words_per_case"] = {"mean": float(np.mean([len(tok(c["text"])) for c in cases])),
                         "min": int(min(len(tok(c["text"])) for c in cases)), "max": int(max(len(tok(c["text"])) for c in cases))}


# ------------------------------------------------------------------ diversity
def self_bleu(toks):
    return float(np.mean([sentence_bleu([t for j, t in enumerate(toks) if j != i], h, smoothing_function=SM)
                          for i, h in enumerate(toks)]))


def distinct(toks, n):
    grams = [tuple(t[i:i + n]) for t in toks for i in range(len(t) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


texts = {c["id"]: c["text"] for c in cases}
ids_all = [c["id"] for c in cases]
pair = {}
for a, b in itertools.combinations(ids_all, 2):
    pair[(a, b)] = pair[(b, a)] = RS.score(texts[a], texts[b])["rougeL"].fmeasure


def rouge_stats(ids):
    pv = [pair[(a, b)] for a, b in itertools.combinations(ids, 2)]
    nn = [max(pair[(a, b)] for b in ids if b != a) for a in ids]
    return {"mean_pairwise": float(np.mean(pv)), "mean_nearest": float(np.mean(nn)), "max": float(max(pv)),
            "share_nearest_ge_0.5": float(np.mean(np.array(nn) >= 0.5)), "pairs_ge_0.7": int(sum(v >= 0.7 for v in pv))}


groups = {g: [c["id"] for c in cases if group(c["id"]) == g] for g in sorted({group(c["id"]) for c in cases})}
groups["All cases"] = ids_all
div = {}
for g, ids in groups.items():
    toks = [tok(texts[i]) for i in ids]
    sub_bleu, sub_d1, sub_d2 = [], [], []
    for _ in range(300):
        pick = rng.choice(len(toks), 49, replace=False)
        st = [toks[k] for k in pick]
        sub_bleu.append(self_bleu(st)); sub_d1.append(distinct(st, 1)); sub_d2.append(distinct(st, 2))
    div[g] = {"n": len(ids), "self_bleu4": self_bleu(toks), "self_bleu4_n49": float(np.mean(sub_bleu)),
              "distinct1_n49": float(np.mean(sub_d1)), "distinct2_n49": float(np.mean(sub_d2)), **rouge_stats(ids)}
    print(f"{g:<38} n={len(ids):<3} Self-BLEU-4 {div[g]['self_bleu4']:.3f} (n=49: {div[g]['self_bleu4_n49']:.3f}) | "
          f"Distinct-1/2 (n=49) {div[g]['distinct1_n49']:.3f}/{div[g]['distinct2_n49']:.3f} | ROUGE-L pairwise "
          f"{div[g]['mean_pairwise']:.3f}, nearest {div[g]['mean_nearest']:.3f}, max {div[g]['max']:.3f}, "
          f"nearest>=0.5 {div[g]['share_nearest_ge_0.5']:.1%}, pairs>=0.7 {div[g]['pairs_ge_0.7']}")
out["diversity"] = div

# within vs between obligation area
same, diff = [], []
for a, b in itertools.combinations(ids_all, 2):
    (same if cat2area[next(c["category"] for c in cases if c["id"] == a)] ==
     cat2area[next(c["category"] for c in cases if c["id"] == b)] else diff).append(pair[(a, b)])
out["rougeL_within_area"] = float(np.mean(same)); out["rougeL_between_area"] = float(np.mean(diff))

# generated cases vs the 51 reference cases
seeds = groups["Company-grounded (TC101-151)"]
gen = groups["Generic (TC001-100)"] + groups["Fictional organizations (TC152-200)"]
nn_seed = [max(pair[(g_, s)] for s in seeds) for g_ in gen]
out["generated_vs_reference"] = {"mean_nearest_rougeL": float(np.mean(nn_seed)), "max_rougeL": float(max(nn_seed)),
                                 "share_ge_0.5": float(np.mean(np.array(nn_seed) >= 0.5))}

# ------------------------------------------------------------------ TF-IDF cosine
from scipy import stats as _st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
X = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", ngram_range=(1, 2), sublinear_tf=True).fit_transform(
    [texts[i] for i in ids_all])
COS = cosine_similarity(X)
idx = {c: k for k, c in enumerate(ids_all)}


def cos_stats(ids):
    k = [idx[i] for i in ids]
    sub = COS[np.ix_(k, k)].copy(); np.fill_diagonal(sub, np.nan)
    tri = sub[np.triu_indices(len(k), 1)]
    nn = np.nanmax(sub, axis=1)
    return {"cos_mean_pairwise": float(np.mean(tri)), "cos_mean_nearest": float(np.mean(nn)), "cos_max": float(np.max(tri)),
            "cos_pairs_ge_0.8": int((tri >= 0.8).sum()), "cos_nearest": nn}


nn_by_group = {}
for g, ids in groups.items():
    cs = cos_stats(ids)
    nn_by_group[g] = cs.pop("cos_nearest")
    div[g].update(cs)
    print(f"{g:<38} TF-IDF cosine pairwise {cs['cos_mean_pairwise']:.3f}, nearest {cs['cos_mean_nearest']:.3f}, "
          f"max {cs['cos_max']:.3f}, pairs>=0.8 {cs['cos_pairs_ge_0.8']}")

# ------------------------------------------------------------------ significance tests
area_of = np.array([cat2area[c["category"]] for c in cases])
iu = np.triu_indices(len(ids_all), 1)
R = np.zeros((len(ids_all), len(ids_all)))
for a_, b_ in itertools.combinations(range(len(ids_all)), 2):
    R[a_, b_] = R[b_, a_] = pair[(ids_all[a_], ids_all[b_])]


def within_between(M, labels):
    same = (labels[:, None] == labels[None, :])[iu]
    v = M[iu]
    return v[same].mean() - v[~same].mean(), v[same].mean(), v[~same].mean()


prng = np.random.default_rng(11)
perm = {}
for name, M in (("rougeL", R), ("tfidf_cosine", COS)):
    obs, ws, bs = within_between(M, area_of)
    null = np.array([within_between(M, prng.permutation(area_of))[0] for _ in range(10000)])
    p = (1 + (null >= obs).sum()) / 10001
    perm[name] = {"within": float(ws), "between": float(bs), "difference": float(obs), "p_one_sided": float(p)}
    print(f"within vs between area ({name}): {ws:.3f} vs {bs:.3f}, permutation p = {p:.2g}")
out["within_between_area"] = perm
g3 = [nn_by_group[g] for g in groups if g != "All cases"]
kw_cos = _st.kruskal(*g3)
nnR = {g: [max(pair[(a_, b_)] for b_ in ids if b_ != a_) for a_ in ids] for g, ids in groups.items() if g != "All cases"}
kw_r = _st.kruskal(*nnR.values())
out["kruskal_nearest"] = {"tfidf_cosine": {"H": float(kw_cos.statistic), "p": float(kw_cos.pvalue)},
                          "rougeL": {"H": float(kw_r.statistic), "p": float(kw_r.pvalue)},
                          "medians_cosine": {g: float(np.median(v)) for g, v in zip([g for g in groups if g != "All cases"], g3)}}
print(f"Kruskal-Wallis nearest similarity across groups: cosine H={kw_cos.statistic:.2f} p={kw_cos.pvalue:.2g}; "
      f"ROUGE-L H={kw_r.statistic:.2f} p={kw_r.pvalue:.2g}; medians {out['kruskal_nearest']['medians_cosine']}")
# size-controlled: nearest-neighbour similarity within random subsets of 49 texts per group (500 draws)
def nn_sub(ids, M_cos):
    k = [idx[i] for i in ids]
    sub = M_cos[np.ix_(k, k)].copy(); np.fill_diagonal(sub, np.nan)
    return np.nanmax(sub, axis=1)


ctrl = {g: [] for g in groups if g != "All cases"}
kw_p = []
for _ in range(500):
    draws = {g: list(prng.choice(groups[g], 49, replace=False)) for g in ctrl}
    vals = {g: nn_sub(v, COS) for g, v in draws.items()}
    for g in ctrl:
        ctrl[g].append(float(np.mean(vals[g])))
    kw_p.append(_st.kruskal(*vals.values()).pvalue)
out["nearest_cosine_n49"] = {g: float(np.mean(v)) for g, v in ctrl.items()}
out["kruskal_n49_median_p"] = float(np.median(kw_p)); out["kruskal_n49_share_p_lt_0.05"] = float(np.mean(np.array(kw_p) < 0.05))
print("size-controlled nearest cosine (n=49):", {g: round(v, 3) for g, v in out["nearest_cosine_n49"].items()},
      f"| Kruskal-Wallis median p {out['kruskal_n49_median_p']:.2f}, share p<0.05 {out['kruskal_n49_share_p_lt_0.05']:.0%}")
nv = sum(c["type"] == "violating" for c in cases)
binom = _st.binomtest(nv, len(cases), 0.5)
tab = np.array([[sum(1 for c in cases if group(c["id"]) == g and c["type"] == t) for t in ("violating", "compliant")]
                for g in sorted({group(c["id"]) for c in cases})])
chi = _st.chi2_contingency(tab)
cnt = np.array([v["violating"] + v["compliant"] for v in cov.values()])
pk = cnt / cnt.sum()
H_norm = float(-(pk * np.log(pk)).sum() / np.log(len(pk)))
out["balance"] = {"binomial_p": float(binom.pvalue), "chi2": float(chi.statistic), "chi2_p": float(chi.pvalue),
                  "chi2_dof": int(chi.dof), "area_entropy_normalized": H_norm,
                  "areas_with_both_labels": int(sum(1 for v in cov.values() if v["violating"] and v["compliant"]))}
print(f"label balance binomial p={binom.pvalue:.2f}; label x group chi2={chi.statistic:.2f} (dof {chi.dof}) p={chi.pvalue:.2f}; "
      f"area evenness (normalized entropy) {H_norm:.2f}; areas with both labels {out['balance']['areas_with_both_labels']}/12")
gv = [idx[i] for i in gen]; sv = [idx[i] for i in seeds]
nn_cos_seed = COS[np.ix_(gv, sv)].max(axis=1)
out["generated_vs_reference"].update({"mean_nearest_cosine": float(nn_cos_seed.mean()), "max_cosine": float(nn_cos_seed.max())})
print(f"generated vs company-grounded: nearest cosine mean {nn_cos_seed.mean():.3f}, max {nn_cos_seed.max():.3f}")

print("coverage:", {a: (v["violating"], v["compliant"]) for a, v in cov.items()})
print("categories", out["n_categories"], "| provisions", out["n_provisions"], out["provisions"])
print("labels", out["labels"], out["labels_by_group"], "| words", out["words_per_case"])
print(f"ROUGE-L within area {out['rougeL_within_area']:.3f} vs between {out['rougeL_between_area']:.3f}")
print("generated vs reference:", {k: round(v, 3) for k, v in out["generated_vs_reference"].items()})
json.dump(out, open(os.path.join(OUTDIR, "dataset_characterization.json"), "w"), indent=1)
