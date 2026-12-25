#!/usr/bin/env python3
"""Builds the lanes of one variant: out/runs/<name>/variant.pt and config.json.

    python scripts/compress.py --model llava15_7b --calib out/calib/<name> --share 0.25 --run-dir out/runs/<name>

`--share` is the part of the visual tokens' work (MACs) in the language model that
the variant keeps, `--widths` the groups of tokens that get a lane of their own,
most salient first, and `--cap` the largest size of a lane's factors in a block,
as a part of the block's weights. `--widths 1`, `--rank`, `--menu` and `--uniform`
are the ablations. Needs the model's weights but no GPU. `--drop N` builds no lanes:
the N most salient tokens keep the original weights and the others never enter the
language model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import solutions  # noqa: E402

from vislane.blocks import blocks_of  # noqa: E402
from vislane.budget import GRID, plan  # noqa: E402
from vislane.lanes import Lanes  # noqa: E402
from vislane.models import load  # noqa: E402

# which replacements a block may use
MENUS = {"all": {}, "factors": {"surrogate": False}, "surrogates": {"factorize": False}, "skip": {"factorize": False, "ranks": (0,)}}
WIDTHS, CAP = (0.05, 0.15, 0.3, 0.5), 0.3


def size(v) -> int:
    if torch.is_tensor(v):
        return v.numel()
    return sum(size(x) for x in (v.values() if isinstance(v, dict) else v)) if isinstance(v, (dict, tuple, list)) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--share", type=float)
    ap.add_argument("--drop", type=int, help="visual tokens to keep, instead of lanes")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--widths", type=float, nargs="+", default=WIDTHS)
    ap.add_argument("--cap", type=float, default=CAP)
    ap.add_argument("--rank", choices=["question", "token", "attention"], default="question", help="what ranks the visual tokens")
    ap.add_argument("--menu", choices=list(MENUS), default="all")
    ap.add_argument("--uniform", action="store_true", help="the same share in every block")
    ap.add_argument("--isotropic", action="store_true", help="the activation-only solutions")
    ap.add_argument("--dtype", default="float16", type=lambda s: getattr(torch, s))
    args = ap.parse_args()
    if (args.share is None) == (args.drop is None):
        ap.error("give --share or --drop")
    out = args.run_dir / "variant.pt"
    if out.exists():
        return print(f"{out} exists")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.drop is not None:
        torch.save({"keep": args.drop, "salience": solutions(args.calib, rank="token")[2]["w"]}, out)
        info = {"model": args.model, "calib": str(args.calib), "keep": args.drop}
        (args.run_dir / "config.json").write_text(json.dumps(info, indent=1))
        return print(json.dumps(info))
    sols, text, salience = solutions(args.calib, args.isotropic, args.rank)
    vlm = load(args.model, dtype=args.dtype)
    blocks, widths = [b for b in blocks_of(vlm) if b.key in sols], tuple(args.widths)
    chosen, loss, share = plan(blocks, sols, args.share, text, widths, args.uniform, cap=args.cap,
                               **{"ranks": GRID} | MENUS[args.menu])
    lanes = Lanes(vlm, blocks)
    lanes.add("run", chosen, sols, widths, salience)
    tmp = out.with_suffix(".tmp")
    torch.save(lanes.variants["run"], tmp)
    tmp.rename(out)
    info = {"model": args.model, "calib": str(args.calib), "asked": args.share, "share": share, "widths": widths, "cap": args.cap, "rank": args.rank,
            "menu": args.menu, "uniform": args.uniform, "isotropic": args.isotropic, "predicted_loss": loss,
            "lane_parameters": size(lanes.variants["run"]["blocks"]),
            "lm_parameters": sum(b.linear(n).weight.numel() for b in blocks for n in (*b.inputs, b.output)),
            "visual_tokens": sols[blocks[-1].key].tokens, "text_tokens": text, "plan": {k: [o.conf for o in c] for k, c in chosen.items()}}
    (args.run_dir / "config.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "plan"}))


if __name__ == "__main__":
    main()
