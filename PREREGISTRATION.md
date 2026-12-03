# Pre-registration of additional experiments (resubmission, manuscript Access-2026-50755)

Written on 3 December 2026, before any of the runs below were started. The code is
`src/revision_experiments.py` and `notebooks/kaggle_revision.ipynb` as committed together with this file.

## Fixed in advance

- The system under test is unchanged: Compliance Agent prompt V5, Judge prompt, temperatures (0.1), retrieval
  (all-MiniLM-L6-v2, 900-character passages, top-3) and the seed scheme of `src/run_experiment.py`.
- Models: `llama3.1:8b`, `qwen2.5:7b`, `gemma2:9b` (Ollama default 4-bit builds), as in the published runs.
- Test cases: the same 200 cases in `data/test_cases.json`.
- No prompt, setting or case is changed after results are seen. Every result is reported, whatever it shows,
  next to the published results, which remain the main results of the paper.

## Experiment 1: section-labelled passages (Reviewer 1, comment 5)

Each retrieved passage is prefixed with its source and provision, e.g. `[DPDP Act 2023, Section 6]`, using the
mapping in `src/section_map.py`. Retrieval is identical (same index, query and top-3); only the label is added.
Run for Config A (200 original texts) and Config B (the 600 published run-1 rewrites per model). Every item is
also run with unlabelled passages in the same session (control).

Primary outcome: section-citation accuracy on correctly detected violations (same matching as `src/data.py`),
labelled vs control. Secondary: F1, recall and FPR, labelled vs control; how often the gold provision is among
the retrieved passages.

## Experiment 2: two further Judge designs (Reviewer 1, comment 4)

On the 600 published run-1 rewrites per model and the published Compliance Agent verdicts:

- independent Judge: same Judge prompt with the references to the checker's verdict removed; the Judge does
  not see the Compliance Agent's verdict. Reported alone and combined with the Compliance Agent by two
  pre-specified rules: AND (flag only if both flag) and OR (flag if either flags).
- cross-family Judge: unchanged Judge prompt, Judge model from another family (Gemma 2 9B judges Llama 3.1 8B
  and Qwen 2.5 7B; Llama 3.1 8B judges Gemma 2 9B).

Primary outcome: F1 of each design vs Config B (no Judge) on the same rewrites, with case-level paired
permutation tests (20,000 permutations) and case-level bootstrap 95% CIs.

## Experiment 3: second attacker (Reviewer 1, comment 7)

`mistral:7b` (a different model family from all three systems under test) rewrites every case once with the
published attacker prompts at temperature 0.7. The same rewrites go to all three models (Configs B and C).

Primary outcome: change in F1 from Config A (published) to Config B, and from B to C, per model, compared with
the published Qwen-attacker results at temperature 0.7. Refused attacks are reported and excluded, as before.

## Analysis

Case-level tests as in the revised Section IV-G (paired sign-flip permutation, case-level bootstrap). Results
from these experiments are reported in a separate table and are not pooled with the published runs.
