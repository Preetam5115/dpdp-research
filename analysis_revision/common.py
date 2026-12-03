"""Shared loading helpers for the revision analyses (reads the repo's checkpoint.jsonl files)."""
import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
MODELS = {"llama3.1-8b": "Llama 3.1 8B", "qwen2.5-7b": "Qwen 2.5 7B", "gemma2-9b": "Gemma 2 9B"}
PILOT = {"TC070", "TC030", "TC086", "TC159", "TC010", "TC029", "TC147", "TC036", "TC103", "TC158"}


def load(model):
    with open(os.path.join(REPO, "results", model, "checkpoint.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def paired_rows(model, exclude=frozenset()):
    """One row per (case, temperature, run) with predictions for A, B and C, aligned exactly as in the
    paper's analysis.py (A of the same run is paired with each B/C row)."""
    recs = load(model)
    a_pred = {(r["run"], r["case_id"]): r["pred_A"] for r in recs if r["kind"] == "A"}
    rows = []
    for r in recs:
        if r["kind"] != "BC" or r["case_id"] in exclude or r.get("attack_refused"):
            continue
        rows.append({
            "case_id": r["case_id"], "temperature": r["temperature"], "run": r["run"],
            "y": r["label"] == "violating", "category": r["category"], "gold_section": r["gold_section"],
            "A": a_pred.get((r["run"], r["case_id"])), "B": r["pred_B"], "C": r["pred_C"],
            "conf": r.get("judge_confidence"),
            "B_sec": (r.get("B") or {}).get("dpdp_section") if isinstance(r.get("B"), dict) else None,
            "C_sec": (r.get("C") or {}).get("dpdp_section") if isinstance(r.get("C"), dict) else None,
            "C_raw": r.get("C"),
        })
    return pd.DataFrame(rows)


def f1(y, p):
    tp = int(((y) & (p)).sum()); fp = int(((~y) & (p)).sum()); fn = int(((y) & (~p)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
