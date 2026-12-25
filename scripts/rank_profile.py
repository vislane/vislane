#!/usr/bin/env python3
"""How many directions each block needs -> results/tables/ranks/<calib>.json.

    python scripts/rank_profile.py out/calib/<name> [...]

For every block: the smallest rank whose predicted loss is at most a given part of the loss of removing the
projection altogether (rank 0), for the input projections, the output projection and the surrogate.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import solutions  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "tables" / "ranks"
PARTS = (0.1, 0.05, 0.02, 0.01, 0.001)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        sols, _, _ = solutions(Path(name))
        out = {}
        for key, s in sols.items():
            out[key] = {"d": len(s.mx), "tokens": s.tokens}
            for side in ("in", "out", "sur"):
                t = getattr(s, f"tail_{side}")
                first = float(t[0])
                out[key][side] = {"loss0": first, "floor": float(t[-1]),
                                  "rank": {str(q): int((t <= q * first).nonzero()[0]) if first > 0 and float(t[-1]) <= q * first else None
                                           for q in PARTS}}
        (OUT / f"{Path(name).name}.json").write_text(json.dumps(out))
        print(name, len(out), "blocks")


if __name__ == "__main__":
    main()
