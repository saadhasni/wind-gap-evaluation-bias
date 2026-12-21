"""Agreement between the first coding (coding.csv) and the blind second coding
(reliability_sample.csv), as set out in PROTOCOL.md (Reliability, Amendment 3).

Cohen's kappa for C5, C6 (not reported vs reported) and C9; percent agreement for C7, C8,
data type and time step. Every disagreement is listed. Writes reliability_results.md.

    python survey/reliability.py [--second PATH] [--out PATH]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = ("measured", "simulated", "reanalysis", "benchmark", "not stated")


def yes_no(v):
    v = v.strip().lower()
    for k in ("yes", "no"):
        if v.startswith(k):
            return k
    raise ValueError(f"expected yes or no, got {v!r}")


def c6(v):
    v = v.strip().lower()
    if not v:
        raise ValueError("empty C6")
    return "not reported" if v.startswith("not reported") else "reported"


def data_type(v):
    v = v.strip().lower()
    for t in TYPES:
        if v.startswith(t):
            return t
    raise ValueError(f"data_type must start with one of {TYPES}, got {v!r}")


def time_step(v):
    v = v.strip().lower()
    if v.startswith("not stated"):
        return frozenset({"not stated"})
    outside = re.sub(r"\(.*?\)", "", v)  # '60 (from 15)' -> main step 60
    nums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", outside)}
    if not nums:
        raise ValueError(f"time step needs a number or 'not stated', got {v!r}")
    return frozenset(nums)


ITEMS = [  # column, normaliser, statistic, label
    ("C5_missing_mentioned", yes_no, "kappa", "C5 missing data mentioned"),
    ("C6_handling", c6, "kappa", "C6 handling (reported or not)"),
    ("C9_persistence", yes_no, "kappa", "C9 persistence benchmark"),
    ("C7_amount_reported", yes_no, "agree", "C7 amount reported"),
    ("C8_gap_structure", yes_no, "agree", "C8 gap structure reported"),
    ("data_type", data_type, "agree", "Data type"),
    ("time_step_min", time_step, "agree", "Time step (any step in common)"),
]


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe == 1:
        return po, None  # both coders used a single, identical category: kappa undefined
    return po, (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", default=HERE / "reliability_sample.csv")
    ap.add_argument("--first", default=HERE / "coding.csv")
    ap.add_argument("--out", default=HERE / "reliability_results.md")
    args = ap.parse_args()

    first = {r["order"]: r for r in csv.DictReader(open(args.first, encoding="utf-8-sig"))}
    second = list(csv.DictReader(open(args.second, encoding="utf-8-sig")))

    errors = []
    for r in second:
        if r["order"] not in first:
            errors.append(f"order {r['order']}: not in coding.csv")
        for col, *_ in ITEMS:
            if not (r.get(col) or "").strip():
                errors.append(f"order {r['order']}: {col} is empty")
    if errors:
        sys.exit("Second coding incomplete:\n  " + "\n  ".join(errors))

    lines = ["# Reliability check", "",
             f"{len(second)} studies coded blind by the second coder and compared with "
             "the first coding (before any discussion).", "",
             "| Item | Agreement | Cohen's kappa |", "|---|---|---|"]
    disagreements = []
    for col, norm, stat, label in ITEMS:
        a, b = [], []
        for r in second:
            try:
                x, y = norm(first[r["order"]][col]), norm(r[col])
            except ValueError as e:
                sys.exit(f"order {r['order']}, {col}: {e}")
            if stat == "agree" and col == "time_step_min":
                same = bool(x & y)
                x, y = (x, x) if same else (x, y)
            a.append(x)
            b.append(y)
            if x != y:
                disagreements.append((r["order"], label, first[r["order"]][col], r[col]))
        if stat == "kappa":
            po, k = cohen_kappa(a, b)
            ks = "undefined (no variation)" if k is None else f"{k:.2f}"
        else:
            po, ks = sum(x == y for x, y in zip(a, b)) / len(a), "not computed"
        lines.append(f"| {label} | {round(po * len(a))}/{len(a)} ({po:.0%}) | {ks} |")

    lines += ["", f"## Disagreements ({len(disagreements)})", ""]
    if disagreements:
        lines += ["| Order | Item | First coding | Second coding |", "|---|---|---|---|"]
        lines += [f"| {o} | {lab} | {f} | {s} |" for o, lab, f, s in disagreements]
    else:
        lines.append("None.")
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
