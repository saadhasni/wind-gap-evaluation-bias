"""Check that the quotes in a coding sheet's evidence column occur in the full texts.

Quotes are the text between double quotes (straight or curly). Matching ignores case,
whitespace, line-break hyphenation and quote/dash styles. The full texts are the
plain-text files in survey/fulltext/<order>.txt (not committed; see fetch_fulltext.py).

    python survey/check_quotes.py SHEET.csv [--orders 5,14,...]
"""
import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(s):
    s = unicodedata.normalize("NFKC", s)  # ligatures such as "\ufb01" -> "fi"
    s = re.sub(r"-\s*\n\s*", "", s)
    s = s.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                                   "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "}))
    return re.sub(r"\s+", " ", s).strip().lower()


def quotes(evidence):
    """Quoted passages; an elided quote ("... [x] ...") is split into its parts."""
    out = []
    for q in re.findall(r'["\u201c](.+?)["\u201d]', evidence):
        out += [p.strip() for p in re.split(r"\.\.\.|\u2026|\[[^\]]*\]", q) if len(p.strip()) >= 12]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--orders", help="comma-separated orders to check (default: all rows)")
    ap.add_argument("--texts", default=HERE / "fulltext")
    args = ap.parse_args()
    keep = set(args.orders.split(",")) if args.orders else None

    total = found = 0
    for r in csv.DictReader(open(args.sheet, encoding="utf-8-sig")):
        if keep and r["order"] not in keep:
            continue
        path = Path(args.texts) / f"{r['order']}.txt"
        if not path.exists():
            print(f"order {r['order']}: no full text at {path}")
            continue
        text = norm(path.read_text(errors="ignore"))
        qs = quotes(r.get("evidence", ""))
        hits = [q for q in qs if norm(q) in text]
        total += len(qs)
        found += len(hits)
        miss = [q for q in qs if q not in hits]
        print(f"order {r['order']}: {len(hits)}/{len(qs)} quotes found")
        for q in miss:
            print(f"    not found: {q[:120]}")
    print(f"\nAll rows: {found}/{total} quotes found in the full texts")
    sys.exit(0 if found == total else 1)


if __name__ == "__main__":
    main()
