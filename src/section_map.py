"""Map each knowledge-base passage (same chunking as src/knowledge_base.py) to the Act section(s) / Rule(s)
it covers, and check whether the passage itself shows that number. Used for R1.5 and by retrieval_check.py.

Body text of the Act marks a section only by "N." at the start of a line (the marginal headings are lost in
PDF extraction); the Rules use "N. Title. —". Headings are accepted only in increasing order, which skips
cross-references and the arrangement-of-sections index."""
import re
import sys

from pypdf import PdfReader

PATTERNS = {"dpdp_act_2023.pdf": ("s", re.compile(r"(?m)^\s*(\d{1,2})\.\s+(?:\(\s?1\)|[A-Z])")),
            "dpdp_act_rules.pdf": ("r", re.compile(r"(?m)^\s*(\d{1,2})\.\s*[A-Z][^—]{2,200}?\.\s*—"))}


def chunk_map(data_dir, chunk_chars=900, overlap=150):
    out = []  # dicts: source, page, k, text, provisions (set of (kind,num)), shows_number (bool)
    for name in ["dpdp_act_2023.pdf", "dpdp_act_rules.pdf", "dpdp_act_summary.pdf"]:
        pages = [re.sub(r"[ \t]+", " ", p.extract_text() or "").strip() for p in PdfReader(f"{data_dir}/{name}").pages]
        heads = []  # (page_index, offset, kind, num) in reading order, monotonic
        if name in PATTERNS:
            kind, pat = PATTERNS[name]
            last = 0
            for pi, text in enumerate(pages):
                for m in pat.finditer(text):
                    n = int(m.group(1))
                    if n == last + 1 or (last and n == last + 2):  # tolerate one missed heading
                        heads.append((pi, m.start(), kind, n)); last = n
        for pi, text in enumerate(pages):
            start, k = 0, 0
            while start < len(text):
                chunk = text[start:start + chunk_chars].strip()
                end = start + chunk_chars
                if len(chunk) > 40:
                    provs, shows = set(), False
                    if heads:
                        before = [h for h in heads if (h[0], h[1]) <= (pi, start)]
                        inside = [h for h in heads if h[0] == pi and start < h[1] < end]
                        if before:
                            provs.add((before[-1][2], before[-1][3]))
                        for h in inside:
                            provs.add((h[2], h[3]))
                        shows = bool(inside)
                    out.append({"id": f"{name}_p{pi + 1}_{k}", "source": name, "text": chunk,
                                "provisions": provs, "starts_section_inside": shows})
                    k += 1
                start += chunk_chars - overlap
    return out


if __name__ == "__main__":
    cm = chunk_map(sys.argv[1] if len(sys.argv) > 1 else "data")
    print("passages:", len(cm))
    for src in sorted({c["source"] for c in cm}):
        cs = [c for c in cm if c["source"] == src]
        mapped = [c for c in cs if c["provisions"]]
        nohead = [c for c in mapped if not c["starts_section_inside"]]
        print(f"{src}: {len(cs)} passages, mapped {len(mapped)}, "
              f"no section number visible in passage: {len(nohead)} ({len(nohead) / max(1, len(mapped)):.0%})")
    act = sorted({n for c in cm for k, n in c["provisions"] if k == "s"})
    rules = sorted({n for c in cm for k, n in c["provisions"] if k == "r"})
    print("Act sections found:", act)
    print("Rules found:", rules)
    s7 = [c for c in cm if ("s", 7) in c["provisions"]]
    print("passages covering Section 7:", len(s7))
