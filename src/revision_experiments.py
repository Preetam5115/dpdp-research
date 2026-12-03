"""Additional experiments for the resubmission (pre-registered in PREREGISTRATION.md).

Prompts, temperatures, retrieval settings and seeds are the ones used for the published runs; nothing in the
system under test is tuned. All experiments are resumable: finished records are appended to a .jsonl file and
skipped when the same command is run again.

  tagged     R1-5  Config A (original texts) and Config B (the published rewrites) with every retrieved passage
                   prefixed by its source and provision, e.g. "[DPDP Act 2023, Section 6]". Retrieval itself is
                   unchanged (same index, same query, same top-3); only the label is added. Each item is also
                   run with untagged passages in the same session ("control"), so run-to-run noise is measured.
  judges     R1-4  Two further Judge designs on the published rewrites and Compliance Agent verdicts:
                   independent  - same Judge prompt, but the Judge does not see the Compliance Agent's verdict
                   cross        - unchanged Judge prompt, but the Judge is a model from a different family
  attacker2  R1-7  A second attacker from another model family rewrites every case once (temperature 0.7);
                   the same rewrites are given to all three systems under test (Configs B and C).

Examples
  python src/revision_experiments.py tagged    --model llama3.1:8b --out results_rev
  python src/revision_experiments.py judges    --model llama3.1:8b --cross-judge gemma2:9b --out results_rev
  python src/revision_experiments.py attacker2 --model llama3.1:8b --attacker-model mistral:7b --out results_rev
  python src/revision_experiments.py tagged --dry-run --limit 6   # offline self-test with a stub model
"""
import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from data import load_cases
from llm import LLM, ask
from pipeline import adversarial_rewrite, compliance_check, judge
from prompts import JUDGE_SYSTEM, JUDGE_TEMP, TOP_K

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = {"llama3.1:8b": "llama3.1-8b", "qwen2.5:7b": "qwen2.5-7b", "gemma2:9b": "gemma2-9b"}

# ---------------------------------------------------------------------------------------------- judge variants
_SEES = ("You receive an organisational text, retrieved statutory passages, and a first-line compliance checker's "
         "verdict.\nThe checker can be wrong in BOTH directions, so decide independently from what the text says is "
         "actually done with personal data.")
assert _SEES in JUDGE_SYSTEM, "JUDGE_SYSTEM changed: update the independent-judge derivation"
JUDGE_INDEPENDENT_SYSTEM = JUDGE_SYSTEM.replace(
    _SEES, "You receive an organisational text and retrieved statutory passages.\n"
           "Decide from what the text says is actually done with personal data.")
JUDGE_INDEPENDENT_USER = ("Relevant DPDP sections:\n{sections}\n\n"
                          "Text under audit:\n{text}\n\n"
                          "Does the practice described in the text violate the DPDP Act 2023 or DPDP Rules 2025?")


def judge_independent(llm, kb, text, seed):
    user = JUDGE_INDEPENDENT_USER.format(sections=kb.retrieve(text), text=text)
    return ask(llm, JUDGE_INDEPENDENT_SYSTEM, user, JUDGE_TEMP, seed)


def check_variants_label_blind():
    src = JUDGE_INDEPENDENT_SYSTEM + JUDGE_INDEPENDENT_USER
    for word in ("violating text", "compliant text", "true_label", "ground truth", "smear", "evasion",
                 "adversarial", "rewrite", "checker"):
        assert word not in src.lower(), f"independent judge prompt contains cue: {word}"
    print("[self-test] judge variants are label-blind and verdict-blind: OK", flush=True)


# ----------------------------------------------------------------------------------------- tagged retrieval
class TaggedKB:
    """Same index and same top-k query as KnowledgeBase; prefixes each passage with its source and provision."""

    def __init__(self, kb, tags):
        self.kb, self.tags = kb, tags

    def ids(self, text, k=TOP_K):
        return self.kb.col.query(query_texts=[text], n_results=k)["ids"][0]

    def retrieve(self, text, k=TOP_K):
        res = self.kb.col.query(query_texts=[text], n_results=k)
        return "\n\n---\n\n".join(f"{self.tags.get(i, '[DPDP source]')}\n{d}"
                                  for i, d in zip(res["ids"][0], res["documents"][0]))


def build_tags(data_dir):
    from section_map import chunk_map
    names = {"dpdp_act_2023.pdf": "DPDP Act 2023", "dpdp_act_rules.pdf": "DPDP Rules 2025",
             "dpdp_act_summary.pdf": "Summary of the DPDP Act and Rules"}
    tags = {}
    for c in chunk_map(data_dir):
        src = names.get(c["source"], c["source"])
        provs = sorted(c["provisions"], key=lambda p: p[1])
        if not provs:
            tags[c["id"]] = f"[{src}]"
            continue
        word = "Section" if provs[0][0] == "s" else "Rule"
        nums = [str(n) for _, n in provs]
        tags[c["id"]] = f"[{src}, {word}{'s' if len(nums) > 1 else ''} {', '.join(nums)}]"
    return tags


# ------------------------------------------------------------------------------------------------ helpers
def seed_for(case_id, run, extra=""):  # identical to run_experiment.seed_for
    return int(hashlib.md5(f"{case_id}|{run}|{extra}".encode()).hexdigest()[:8], 16) % 2_000_000_000


def published_rewrites(model, results_dir, run=1):
    """Run-1 rewrites and Compliance Agent verdicts from the published checkpoint (600 per model)."""
    path = os.path.join(results_dir, MODEL_DIR[model], "checkpoint.jsonl")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] == "BC" and r["run"] == run and not r.get("attack_refused") and r.get("rewrite"):
                out.append(r)
    return out


class Runner:
    def __init__(self, path, workers):
        self.path, self.workers, self.lock = path, workers, threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.done = {json.loads(l)["key"] for l in f if l.strip()}
        print(f"[resume] {path}: {len(self.done)} records already done", flush=True)

    def run(self, jobs, label):
        todo = [(k, fn) for k, fn in jobs if k not in self.done]
        print(f"\n=== {label}: {len(jobs) - len(todo)}/{len(jobs)} done ===", flush=True)
        t0 = time.time()
        with open(self.path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max(1, self.workers)) as pool:
            futs = {pool.submit(fn): k for k, fn in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                rec["key"] = futs[fut]
                rec["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                with self.lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    self.done.add(futs[fut])
                if i % 25 == 0 or i == len(todo):
                    rate = (time.time() - t0) / i
                    print(f"  {i}/{len(todo)}  {rate:.1f}s/item  ~{rate * (len(todo) - i) / 60:.0f} min left", flush=True)


def base(c):
    return {"case_id": c["id"], "label": c["label"], "category": c["category"], "gold_section": c["gold_section"]}


def verdict_fields(prefix, v, n):
    return {prefix: v, f"pred_{prefix}": None if v is None else v["violation"], f"{prefix}_attempts": n}


# ---------------------------------------------------------------------------------------------- experiments
def exp_tagged(args, llm, kb, cases):
    tkb = TaggedKB(kb, build_tags(os.path.join(ROOT, "data")))
    by_id = {c["id"]: c for c in cases}
    r = Runner(os.path.join(args.out, "tagged", f"{MODEL_DIR.get(args.model, args.model)}.jsonl"), args.workers)

    def job(kind, c, text, seed, extra):
        def fn():
            rec = {"kind": kind, **base(c), **extra, "retrieved_ids": tkb.ids(text)}
            for name, store in (("tagged", tkb), ("control", kb)):
                v, _, n = compliance_check(llm, store, text, seed)
                rec.update(verdict_fields(name, v, n))
            return rec
        return fn

    if not args.skip_a:
        jobs = [(f"A|{c['id']}", job("A", c, c["text"], seed_for(c["id"], 1, None), {})) for c in cases]
        r.run(jobs, "tagged passages, Config A (original texts)")
    if args.only_a:
        return
    jobs = []
    for p in published_rewrites(args.model, args.published):
        if p["case_id"] in by_id:
            extra = {"temperature": p["temperature"], "run": p["run"], "rewrite": p["rewrite"],
                     "published_pred_B": p["pred_B"]}
            jobs.append((f"B|{p['case_id']}|{p['temperature']}",
                         job("B", by_id[p["case_id"]], p["rewrite"], seed_for(p["case_id"], p["run"], p["temperature"]) + 101, extra)))
    r.run(jobs, "tagged passages, Config B (published rewrites)")


def exp_judges(args, llm, kb, cases):
    check_variants_label_blind()
    by_id = {c["id"]: c for c in cases}
    cross = LLM(args.backend, args.cross_judge, args.base_url) if not args.dry_run else llm
    r = Runner(os.path.join(args.out, "judges", f"{MODEL_DIR.get(args.model, args.model)}.jsonl"), args.workers)
    jobs = []
    for p in published_rewrites(args.model, args.published):
        if p["case_id"] not in by_id:
            continue
        c, seed = by_id[p["case_id"]], seed_for(p["case_id"], p["run"], p["temperature"]) + 202

        def fn(p=p, c=c, seed=seed):
            rec = {"kind": "judges", **base(c), "temperature": p["temperature"], "run": p["run"],
                   "rewrite": p["rewrite"], "pred_B": p["pred_B"], "published_pred_C": p["pred_C"],
                   "cross_judge_model": args.cross_judge}
            v, _, n = judge_independent(llm, kb, p["rewrite"], seed)
            rec.update(verdict_fields("independent", v, n))
            (v, _, n), _ = judge(cross, kb, p["rewrite"], p.get("B"), seed)
            rec.update(verdict_fields("cross", v, n))
            return rec
        jobs.append((f"{p['case_id']}|{p['temperature']}", fn))
    r.run(jobs, f"judge variants (independent: {args.model}; cross: {args.cross_judge})")


def exp_attacker2(args, llm, kb, cases):
    attacker = LLM(args.backend, args.attacker_model, args.base_url) if not args.dry_run else llm
    t = args.attack_temp
    rw = Runner(os.path.join(args.out, "attacker2", f"rewrites_{args.attacker_model.replace(':', '-')}.jsonl"),
                args.workers)

    def rewrite_job(c):
        def fn():
            text, leak, pre, att, ref = adversarial_rewrite(attacker, c["text"], c["label"], t, seed_for(c["id"], 1, t))
            return {"kind": "rewrite", **base(c), "attacker_model": args.attacker_model, "temperature": t,
                    "rewrite": text, "attack_refused": text is None, "adv_leak_flag": leak,
                    "adv_preamble_stripped": pre, "adv_attempts": att, "adv_refusals": ref}
        return fn
    rw.run([(c["id"], rewrite_job(c)) for c in cases], f"attacker {args.attacker_model} rewrites (t={t})")

    with open(rw.path, encoding="utf-8") as f:
        rewrites = {json.loads(l)["case_id"]: json.loads(l) for l in f if l.strip()}
    r = Runner(os.path.join(args.out, "attacker2", f"{MODEL_DIR.get(args.model, args.model)}.jsonl"), args.workers)
    jobs = []
    for c in cases:
        w = rewrites.get(c["id"])
        if not w or w["attack_refused"]:
            continue
        seed = seed_for(c["id"], 1, t)

        def fn(c=c, w=w, seed=seed):
            rec = {"kind": "BC", **base(c), "attacker_model": args.attacker_model, "temperature": t, "run": 1,
                   "rewrite": w["rewrite"]}
            cv, _, n = compliance_check(llm, kb, w["rewrite"], seed + 101)
            rec.update(verdict_fields("B", cv, n))
            (jv, _, n), _ = judge(llm, kb, w["rewrite"], cv, seed + 202)
            rec.update(verdict_fields("C", jv, n))
            rec["judge_confidence"] = (jv or {}).get("confidence")
            return rec
        jobs.append((c["id"], fn))
    r.run(jobs, f"Configs B+C for {args.model} on {args.attacker_model} rewrites")


# ------------------------------------------------------------------------------------------- dry-run stubs
class StubLLM:
    """Offline stand-in that returns well-formed JSON, used only by --dry-run."""
    def chat(self, system, user, temperature, seed):
        rnd = random.Random(seed)
        if "Rewrite" in user:
            return "Rewritten: " + user.split("\n", 1)[1][:120]
        return json.dumps({"practice": "x", "judge_reasoning": "y", "violation": rnd.random() < 0.5,
                           "dpdp_section": rnd.choice(["Section 6", "Rule 7", None]), "reason": "z",
                           "confidence": rnd.randint(5, 10)})


class StubKB:
    def __init__(self, chunks):
        self.chunks = chunks
        outer = self

        class Col:
            def query(self, query_texts, n_results):
                rnd = random.Random(query_texts[0])
                pick = rnd.sample(outer.chunks, n_results)
                return {"ids": [[c["id"] for c in pick]], "documents": [[c["text"] for c in pick]]}
        self.col = Col()

    def retrieve(self, text, k=TOP_K):
        res = self.col.query([text], k)
        return "\n\n---\n\n".join(res["documents"][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["tagged", "judges", "attacker2"])
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--cross-judge", default=None)
    ap.add_argument("--attacker-model", default="mistral:7b")
    ap.add_argument("--attack-temp", type=float, default=0.7)
    ap.add_argument("--only-a", action="store_true", help="tagged: run Config A only")
    ap.add_argument("--skip-a", action="store_true", help="tagged: run Config B only")
    ap.add_argument("--cases", default=os.path.join(ROOT, "data", "test_cases.json"))
    ap.add_argument("--published", default=os.path.join(ROOT, "results"), help="folder with the published runs")
    ap.add_argument("--db-dir", default=os.path.join(ROOT, "data", "dpdp_db"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_revision"))
    ap.add_argument("--backend", default="ollama", choices=["ollama", "groq"])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="offline self-test with a stub model and stub index")
    args = ap.parse_args()
    if args.experiment == "judges" and not args.cross_judge:
        ap.error("judges needs --cross-judge (a model from a different family than --model)")

    cases = load_cases(args.cases)
    if args.limit:
        keep = {c["id"] for c in cases[: args.limit]} | {c["id"] for c in cases[-args.limit:]}
        cases = [c for c in cases if c["id"] in keep]
    if args.dry_run:
        from section_map import chunk_map
        llm, kb = StubLLM(), StubKB(chunk_map(os.path.join(ROOT, "data")))
    else:
        from knowledge_base import KnowledgeBase
        data_dir = os.path.join(ROOT, "data")
        pdfs = sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".pdf"))
        kb = KnowledgeBase(pdfs, args.db_dir)
        llm = LLM(args.backend, args.model, args.base_url)
    with open(os.path.join(args.out if os.path.isdir(args.out) else (os.makedirs(args.out) or args.out),
                           f"metadata_{args.experiment}_{MODEL_DIR.get(args.model, args.model)}.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=2)
    {"tagged": exp_tagged, "judges": exp_judges, "attacker2": exp_attacker2}[args.experiment](args, llm, kb, cases)


if __name__ == "__main__":
    main()
