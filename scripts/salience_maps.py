#!/usr/bin/env python3
"""Where the salient tokens lie -> results/tables/maps.json: LLaVA-1.5-7B on the photographs of results/photos.

    python scripts/salience_maps.py --calib out/calib/llava15_7b-general-s0

For every photograph and question: the model's own answer, and per patch (24 x 24, the photograph padded to a square)
the gradient energy of that answer and the fitted salience, which does not depend on the question.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from vislane.blocks import blocks_of
from vislane.models import load
from vislane.moments import Moments
from vislane.salience import energies

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = {"chelsea.png": ("What animal is this?", "What color are its eyes?"),
             "coffee.png": ("What is in the cup?", "Where is the spoon?"),
             "rocket.jpg": ("What is happening in the picture?", "How many towers stand around the rocket?")}


class Energies(Moments):
    """The records of the tokens only."""

    def _add(self, *_): ...

    def on_x(self, *_): ...

    def on_y(self, *_): ...


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=16)
    args = ap.parse_args()
    vlm = load("llava15_7b", device="cuda", dtype=torch.bfloat16)
    w = torch.load(args.calib / "salience.pt", weights_only=True)["salience"]["token"]["w"]
    m, out = Energies(blocks_of(vlm), vlm.lm), []
    for name, questions in QUESTIONS.items():
        img = Image.open(ROOT / "results" / "photos" / name).convert("RGB")
        for q in questions:
            prompt = q + "\nAnswer the question using a single word or phrase."
            inp, k = vlm.respond(prompt, img, 32)
            m.step(vlm.model, inp, inp["input_ids"] == vlm.image_token, draws=args.draws, positions=k,
                   generator=torch.Generator().manual_seed(0))
            row = m.rows.pop()
            answer = vlm.tokenizer.decode(inp["input_ids"][0, -k + 1:], skip_special_tokens=True) if k > 1 else ""
            out.append({"image": name, "size": img.size, "question": q, "answer": answer, "energy": energies([row])[0].tolist(),
                        "salience": (row["x"].float() @ w).tolist()})
            print(name, "|", q, "|", answer, flush=True)
    path = ROOT / "results" / "tables" / "maps.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
