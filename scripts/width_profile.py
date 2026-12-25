#!/usr/bin/env python3
"""What the ranking of the visual tokens is worth -> results/tables/widths/<calib>.json (CPU, no weights).

    python scripts/width_profile.py <model> out/calib/<name>

The part of the gradient energy that several rankings of the tokens find, and the predicted loss and stored factors of
lanes with one to five widths, under several caps on the factors.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import solutions  # noqa: E402
from compress import CAP  # noqa: E402

from vislane.budget import plan, stored  # noqa: E402
from vislane.cost import MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "tables" / "widths"
WIDTHS = {"1": (1.0,), "2": (0.2, 0.8), "3": (0.2, 0.3, 0.5), "4": (0.05, 0.15, 0.3, 0.5), "5": (0.02, 0.05, 0.13, 0.3, 0.5)}


def main():
    model, calib = sys.argv[1], Path(sys.argv[2])
    sols = {r: solutions(calib, rank=r) for r in ("question", "token", "attention")}
    blocks = MODELS[model][0].blocks()
    weights = sum(b.d * (sum(b.widths) + b.hidden) for b in blocks)
    out = {"model": model, "found": torch.load(calib / "salience.pt", weights_only=True)["found"], "plans": {}}
    cases = [(n, CAP, "question") for n in WIDTHS] + [("4", c, "question") for c in (None, 0.2, 0.1)] + [("1", None, "question"), ("4", CAP, "token"), ("4", CAP, "attention")]
    for name, cap, rank in cases:
        row = {}
        for share in (0.35, 0.25, 0.15, 0.1, 0.05):
            chosen, loss, got = plan(blocks, sols[rank][0], share, sols[rank][1], WIDTHS[name], cap=cap)
            row[str(share)] = {"loss": loss, "share": got, "stored": sum(stored(b, chosen[b.key]) for b in blocks) / weights}
        out["plans"][f"{name}, cap {cap}, {rank}"] = row
        print(f"{name} widths, cap {cap}, {rank}: " + "  ".join(f"{s}: {r['loss']:.4f} ({r['stored']:.2f})" for s, r in row.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{calib.name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
