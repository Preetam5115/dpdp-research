# Materials added for the resubmission (manuscript Access-2026-50755)

Everything below was added after the first review. The original code, data and results are unchanged.

| Path | What it is | Manuscript |
|---|---|---|
| `PREREGISTRATION.md` | Written plan of the three follow-up experiments, fixed before they were run | Section V-E |
| `src/revision_experiments.py` | Code of the follow-up experiments (section-labeled passages, Judge designs, second attacker) | Section V-E |
| `src/section_map.py` | Maps each knowledge-base passage to the Act section or Rule it belongs to | Sections V-C, V-E |
| `notebooks/kaggle_revision.ipynb` | Notebook used to run the follow-up experiments on Kaggle (2× T4) | Section V-E |
| `results_revision/` | Raw outputs of the follow-up experiments (one JSON line per item) and model versions | Section V-E, Table VIII |
| `analysis_revision/` | Analysis scripts for all new results; `outputs/` holds their result files | Sections IV-G, V-C to V-E |
| `data/gold_section_corrections.json` | Five provision annotations corrected after the experiments (labels unchanged); used by the coverage analysis | Sections IV-E, V-C |
| `audits/expert_audit/` | Expert label audit: blank annotation sheet, the annotator's labels, and the key mapping each item to model, temperature, run and case | Section V-D, Table VII |

## Reproducing the new results

From the repository root (Python 3 with `numpy`, `pandas`, `scipy`, `statsmodels`, `openpyxl`, `pypdf`):

```
python analysis_revision/stats_revision.py      # Table VI: case-level tests (permutation, Wilcoxon, GEE, stratified McNemar)
python analysis_revision/subgroups.py           # Section V-C: results by group of cases
python analysis_revision/citations.py           # Section V-C: citation error analysis
python analysis_revision/judge_threshold.py     # Section V-E: Judge confidence (AUROC)
python analysis_revision/audit2_rescore.py      # Section V-D, Table VIII: expert audit re-scoring
python analysis_revision/revision_results.py    # Section V-E, Table IX: follow-up experiments
python analysis_revision/dataset_characterization.py   # Section IV-E, Table II: coverage and lexical diversity (needs nltk, rouge-score, scikit-learn)
python analysis_revision/figures.py             # Figs. 2-4 (needs matplotlib)
```

`analysis_revision/label_sensitivity.py` is an additional sensitivity analysis of the first audit;
`analysis_revision/build_audit_pack.py` draws the audit sample and builds the annotation sheet.

## Expert audit

The annotator, who has legal training and asked to remain anonymous, labeled 90 rewrites without seeing the
ground-truth labels, the models or the system's verdicts. They used an AI tool only for language editing of the
optional free-text notes; all labels are their own judgment.
