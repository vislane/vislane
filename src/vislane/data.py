"""Calibration samples and multiple-choice benchmarks.

Both follow LSVD's released protocol: the calibration rows are drawn with
replacement from ScienceQA's image-grounded training problems after
`random.seed(seed)`, and the benchmarks are VLMEvalKit's TSV files, with its
prompts and its answer matching.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import string
from pathlib import Path

import pandas as pd
from PIL import Image


def calibration_rows(root: str | Path, nsamples: int, seed: int) -> list[dict]:
    """[{image: path, question, answer}] from LLaVA's QCM-LEA conversion of ScienceQA-train."""
    root = Path(root)
    data = json.loads((root / "llava_train_QCM-LEA.json").read_text())
    rng = random.Random(seed)                       # the same stream as random.seed(seed)
    rows = []
    for _ in range(nsamples):
        line = data[rng.randint(0, len(data) - 1)]
        rows.append({
            "image": str(root / "images" / "train" / line["image"]),
            "question": line["conversations"][0]["value"].replace("<image>", "").strip(),
            "answer": line["conversations"][1]["value"].strip(),
        })
    return rows


def as_line(row: dict) -> dict:
    """A calibration row in the form of a benchmark line: question, hint, A, B, ..."""
    q, rest = row["question"].split("\nContext: ", 1)
    hint, opts = rest.rsplit("\nOptions: ", 1)
    found = re.findall(r"\(([A-Z])\) (.*?)(?= \([A-Z]\) |$)", opts, re.S)
    line = {"question": q, **dict(found)}
    return line if hint.strip() in ("", "N/A") else line | {"hint": hint}


def instruction_rows(root: str | Path, nsamples: int, seed: int) -> list[dict]:
    """[{image: PIL, prompt}]: images and first questions of LLaVA-1.5's instruction mixture (scripts/fetch_calibration.py)."""
    root = Path(root)
    rows = json.loads((root / "draws.json").read_text())[str(seed)][:nsamples]
    if len(rows) < nsamples:
        raise ValueError(f"seed {seed} has {len(rows)} prompts, not {nsamples}")
    return [{"prompt": r["prompt"], "image": Image.open(root / "images" / r["image"]).convert("RGB")} for r in rows]


def load_benchmark(path: str | Path) -> pd.DataFrame:
    """A VLMEvalKit TSV; an `image` cell that holds another row's index is resolved."""
    df = pd.read_csv(path, sep="\t")
    df["index"] = df["index"].astype(str)
    if "image" in df:
        images = dict(zip(df["index"], df["image"].astype(str)))
        df["image"] = [images[s] if len(s) <= 64 and s in images else s for s in df["image"].astype(str)]
    return df


def decode_image(b64: str) -> Image.Image:
    """The image VLMEvalKit hands to a model: decoded, re-encoded as JPEG, reloaded."""
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def options(line) -> dict[str, str]:
    return {c: line[c] for c in string.ascii_uppercase if c in line and not pd.isna(line[c])}


def _hint(line):
    return line["hint"] if "hint" in line and not pd.isna(line["hint"]) else None


def native_prompt(line) -> str:
    """VLMEvalKit's ImageMCQDataset.build_prompt."""
    out = "" if _hint(line) is None else f"Hint: {_hint(line)}\n"
    out += f"Question: {line['question']}\n"
    opts = options(line)
    if opts:
        out += "Options:\n" + "".join(f"{k}. {v}\n" for k, v in opts.items())
        out += "Please select the correct answer from the options above. \n"
    return out


def llava_prompt(line) -> str:
    """The LLaVA prompt of LSVD's evaluator."""
    q = line["question"] if _hint(line) is None else f"{_hint(line)}\n{line['question']}"
    opts = options(line)
    q += "".join(f"\n{k}. {v}" for k, v in opts.items())
    return q + ("\nAnswer with the option's letter from the given choices directly." if opts
                else "\nAnswer the question directly.")


def infer_choice(answer: str, choices: dict[str, str]) -> str | None:
    """VLMEvalKit's rule-based matching (can_infer): an option letter, 'Z' for a refusal, or None."""
    answer = str(answer)
    for err in ("Sorry, I can't help with images of people yet.", "I can't process this file.",
                "I'm sorry, but without the image provided", "Cannot determine the answer"):
        if err in answer:
            return "Z"
    mod = answer
    for c in ".()[],:;!*#{}":
        mod = mod.replace(c, " ")
    splits = [x.strip() for x in mod.split()]
    present = [c for c in choices if c in splits]
    if len(present) == 1 and splits.index(present[0]) > len(splits) - 5:
        return present[0]
    if not present and "Z" in splits:
        return "Z"
    low = answer.lower()
    texts = {k: str(v).lower() for k, v in choices.items()}
    if len(low) > 2 * sum(len(v) for v in texts.values()):
        return None
    hits = [k for k, v in texts.items() if v in low]
    return hits[0] if len(hits) == 1 else None
