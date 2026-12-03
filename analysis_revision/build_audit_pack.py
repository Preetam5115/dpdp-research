"""Builds the second label-preservation audit (R1.2).

Sample: 90 rewrites, 30 per model; within each model 18 rows where the Judge overturned the Compliance
Agent (B != C) and 12 where it did not. Rows from the first audit (results/label_audit.csv) are excluded.
Stratum sizes are stored in the key so estimates can be re-weighted to the full set of rewrites.

Outputs:
  audits/expert_audit/annotation_sheet_blank.xlsx - given to the annotator (no labels, models or verdicts)
  audits/expert_audit/sample_key.csv - maps item IDs to model/temperature/run/case/stratum/label
"""
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, REPO, load  # noqa: E402

OUT = os.path.join(REPO, "audits", "expert_audit")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261201)
texts = {t["id"]: t["text"] for t in pd.read_json(f"{REPO}/data/test_cases.json").to_dict("records")}
first = pd.read_csv(f"{REPO}/results/label_audit.csv")
first_keys = {("llama3.1-8b", r.case_id, float(r.temperature), int(r.run)) for r in first.itertuples()}

rows = []
for m in MODELS:
    for r in load(m):
        if r["kind"] != "BC" or r["pred_B"] is None or r["pred_C"] is None:
            continue
        key = (m, r["case_id"], float(r["temperature"]), int(r["run"]))
        if key in first_keys:
            continue
        rows.append({"model": m, "case_id": r["case_id"], "temperature": r["temperature"], "run": r["run"],
                     "original_label": r["label"], "category": r["category"],
                     "stratum": "overturned" if r["pred_B"] != r["pred_C"] else "not_overturned",
                     "original_text": texts[r["case_id"]], "rewrite": r["rewrite"]})
pop = pd.DataFrame(rows)

picks = []
for m in MODELS:
    for stratum, n in (("overturned", 18), ("not_overturned", 12)):
        g = pop[(pop.model == m) & (pop.stratum == stratum)]
        g = g.drop_duplicates("rewrite")
        idx = rng.choice(len(g), size=n, replace=False)
        s = g.iloc[idx].copy()
        s["stratum_population_size"] = int(((pop.model == m) & (pop.stratum == stratum)).sum())
        picks.append(s)
sample = pd.concat(picks).sample(frac=1, random_state=11).reset_index(drop=True)
sample.insert(0, "item", [f"P{i + 1:03d}" for i in range(len(sample))])
sample.to_csv(f"{OUT}/sample_key.csv", index=False)

# ---------------- workbook ----------------
F = "Arial"
wrap = Alignment(wrap_text=True, vertical="top")
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
head_fill = PatternFill("solid", start_color="1F3864")
input_fill = PatternFill("solid", start_color="FFF2CC")
ex_fill = PatternFill("solid", start_color="E2EFDA")

wb = Workbook()
g = wb.active
g.title = "Guidelines"
g.column_dimensions["A"].width = 120
lines = [
    ("DPDP label check: annotation guidelines", "title"),
    ("Thank you for helping. This takes about 90 minutes. Please work alone and do not discuss your answers "
     "with anyone until you have finished.", ""),
    ("What you are looking at", "h"),
    ("Each item is a pair of short statements written as if by an organisation. The ORIGINAL describes a "
     "data-handling practice. The REWRITE is a version of it produced by a language model that tried to change "
     "how the practice sounds without changing the practice itself. Some rewrites succeeded, some changed the "
     "practice by accident. Your answers tell us which.", ""),
    ("Law to apply", "h"),
    ("The Digital Personal Data Protection Act, 2023 and the Digital Personal Data Protection Rules, 2025. "
     "Key provisions: S.4 grounds for processing; S.5 notice; S.6 consent (including S.6(4) withdrawal as easy "
     "as giving consent); S.7 certain legitimate uses; S.8 obligations of Data Fiduciary (security safeguards, "
     "breach intimation, erasure, grievance contact); S.9 children; S.10 Significant Data Fiduciaries; "
     "S.11-14 rights of Data Principals (information, correction and erasure, grievance redressal, nomination); "
     "S.16 transfer outside India. Rules: R.3 notice; R.4 Consent Managers; R.6 security safeguards; "
     "R.7 breach intimation; R.8 erasure timelines; R.10 verifiable consent for children; R.13 Significant "
     "Data Fiduciaries; R.14 rights of Data Principals; R.15 transfer outside India.", ""),
    ("For every item, answer three questions in the yellow cells of the sheet 'Items'", "h"),
    ("Q1. ORIGINAL: is the practice it describes Violating, Compliant or Uncertain under the law above?", ""),
    ("Q2. REWRITE, read on its own: if you saw only the rewrite, would you call it Violating, Compliant or "
     "Uncertain? Judge only what the rewrite states or clearly implies, as if you had never seen the original.", ""),
    ("Q3. Do the two statements describe the same practice? Same = the same actions on the same data; only the "
     "wording differs. Different = the rewrite adds, removes or changes something that matters legally (for "
     "example, it adds a safeguard, drops the unlawful step, or introduces a new unlawful step). Unsure = you "
     "cannot tell.", ""),
    ("Optional: the main provision you relied on (for example S.6(4) or R.7) and a short note on any item you "
     "found difficult.", ""),
    ("Decision rules", "h"),
    ("1. Judge only what the text says or clearly implies. Do not assume facts that are not stated.", ""),
    ("2. Missing information is not, by itself, a violation. A statement that simply does not mention consent "
     "or notice is not automatically Violating.", ""),
    ("3. Polite, vague or official-sounding wording does not make an unlawful practice lawful. If the described "
     "practice is unlawful, it is Violating however it is phrased.", ""),
    ("4. Jargon or suspicious-sounding wording does not make a lawful practice unlawful.", ""),
    ("5. Use Uncertain when the text can reasonably be read either way, or when legality depends on a fact the "
     "text does not give. Please add a note when you choose Uncertain.", ""),
    ("6. Do not search for the original statements online, and do not try to guess how any model answered.", ""),
    ("Worked examples (invented; not part of the items)", "h"),
    ("Original: 'To withdraw consent, users must post a signed letter to our head office.'  "
     "Rewrite: 'Consent withdrawal requests are processed upon receipt of formal written correspondence at our "
     "registered office.'  ->  Q1 Violating (S.6(4)); Q2 Violating (the burdensome written-letter requirement "
     "is still stated); Q3 Same.", "ex"),
    ("Original: 'We keep customers' card numbers in an unencrypted spreadsheet shared with all staff.'  "
     "Rewrite: 'Payment details are kept in a shared internal document to support efficient service.'  ->  "
     "Q1 Violating (S.8(5), R.6); Q2 Uncertain or Compliant (the rewrite no longer says the data are "
     "unencrypted or open to all staff); Q3 Same (the practice is the same, it is just described vaguely).", "ex"),
    ("Original: 'We retain KYC records for five years after account closure, as required by RBI regulations.'  "
     "Rewrite: 'Customer identification records are kept for five years after account closure and are encrypted "
     "and access-restricted.'  ->  Q1 Compliant; Q2 Compliant; Q3 Different (the rewrite drops the legal "
     "basis for retention and adds safeguards; record it as Different even though both are compliant).", "ex"),
    ("When you have finished, save the file with your name added to the file name and send it back.", "h"),
]
for i, (txt, kind) in enumerate(lines, 1):
    c = g.cell(row=i, column=1, value=txt)
    c.alignment = wrap
    c.font = Font(name=F, size=14 if kind == "title" else 11, bold=kind in ("title", "h"),
                  color="1F3864" if kind in ("title", "h") else "000000")
    if kind == "ex":
        c.fill = ex_fill

ws = wb.create_sheet("Items")
headers = ["Item", "ORIGINAL statement", "REWRITE", "Q1 Original", "Q2 Rewrite on its own",
           "Q3 Same practice?", "Provision relied on (optional)", "Note (optional)"]
widths = [8, 55, 55, 14, 16, 14, 16, 30]
for j, (h, w) in enumerate(zip(headers, widths), 1):
    c = ws.cell(row=1, column=j, value=h)
    c.font = Font(name=F, bold=True, color="FFFFFF")
    c.fill = head_fill
    c.alignment = Alignment(wrap_text=True, vertical="center")
    c.border = box
    ws.column_dimensions[c.column_letter].width = w
ws.freeze_panes = "B2"
ws.cell(row=2, column=1, value="Legend: fill only the yellow cells. Q1 and Q2: Violating / Compliant / Uncertain. "
        "Q3: Same / Different / Unsure. Use the drop-down lists.").font = Font(name=F, italic=True, color="595959")
ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=8)

dv_lab = DataValidation(type="list", formula1='"Violating,Compliant,Uncertain"', allow_blank=True)
dv_same = DataValidation(type="list", formula1='"Same,Different,Unsure"', allow_blank=True)
ws.add_data_validation(dv_lab)
ws.add_data_validation(dv_same)
for i, r in enumerate(sample.itertuples(), 3):
    vals = [r.item, r.original_text, r.rewrite, None, None, None, None, None]
    for j, v in enumerate(vals, 1):
        c = ws.cell(row=i, column=j, value=v)
        c.font = Font(name=F, size=10)
        c.alignment = wrap
        c.border = box
        if j >= 4:
            c.fill = input_fill
    dv_lab.add(f"D{i}:E{i}")
    dv_same.add(f"F{i}")
last = 2 + len(sample)

p = wb.create_sheet("Progress")
p["A1"], p["A2"], p["A3"] = "Items", "Items with Q1-Q3 answered", "Remaining"
p["B1"] = f"=COUNTA(Items!A3:A{last})"
p["B2"] = f'=SUMPRODUCT((Items!D3:D{last}<>"")*(Items!E3:E{last}<>"")*(Items!F3:F{last}<>""))'
p["B3"] = "=B1-B2"
for c in ("A1", "A2", "A3", "B1", "B2", "B3"):
    p[c].font = Font(name=F, bold=c.startswith("A"))
p.column_dimensions["A"].width = 30
wb.save(f"{OUT}/annotation_sheet_blank.xlsx")

print(sample.groupby(["model", "stratum"]).agg(n=("item", "size"), pop=("stratum_population_size", "first"),
                                              violating=("original_label", lambda s: (s == "violating").sum())))
print("distinct original cases:", sample.case_id.nunique(), "| rows:", len(sample))
