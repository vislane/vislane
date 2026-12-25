#!/usr/bin/env python3
"""SEED-Bench by type of question -> results/tables/categories.json.

    python scripts/seed_categories.py --tsv <data>/lmudata/SEEDBench_IMG.tsv out/runs      (standard library only)

For every run that has answered all the questions: how many there are of each type, and how many it answered correctly.
Runs of earlier calls stay in the file.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "tables" / "categories.json"


def types(tsv: Path) -> dict[str, str]:
    csv.field_size_limit(sys.maxsize)                                # the images are fields of the file
    with open(tsv, newline="") as f:
        return {r["index"]: r["category"] for r in csv.DictReader(f, delimiter="\t")}


def hits(run: Path) -> dict[str, int]:
    rec = {}
    for f in sorted(run.glob("SEEDBench_IMG.*of*.jsonl")):
        for line in f.read_text().splitlines():
            if line:
                r = json.loads(line)
                rec[r["index"]] = r["hit"]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args()
    kind = types(args.tsv)
    total, table = Counter(kind.values()), json.loads(args.out.read_text()) if args.out.exists() else {}
    for run in sorted(p for folder in args.runs for p in folder.iterdir() if p.is_dir()):
        rec = hits(run)
        if set(rec) != set(kind):
            continue                                                 # not evaluated on SEED-Bench, or not yet complete
        right = Counter(kind[i] for i, h in rec.items() if h)
        table[run.name] = {k: [n, right[k]] for k, n in total.most_common()}
        print(run.name, {k: round(100 * right[k] / n, 1) for k, n in total.most_common()})
    args.out.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
