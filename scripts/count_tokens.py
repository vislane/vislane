#!/usr/bin/env python3
"""Average prompt of every model -> results/tables/tokens.json (CPU; needs the processors and the benchmark file).

For random ScienceQA test questions in protocol A's prompt: visual tokens and text tokens of the language model,
and patches that go through the vision encoder.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from vislane import data, models  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "tables" / "tokens.json"


def shell(name: str):
    """A VLM without its weights: processor, tokenizer and prompts only."""
    from transformers import AutoConfig, AutoProcessor
    vlm = object.__new__(models.FAMILY[name])
    vlm.name, vlm.device, vlm.dtype = name, torch.device("cpu"), torch.float32
    vlm.processor = AutoProcessor.from_pretrained(models.HF_ID[name])
    vlm.tokenizer = vlm.processor.tokenizer
    cfg = AutoConfig.from_pretrained(models.HF_ID[name])
    vlm.image_token = getattr(cfg, "image_token_id", None) or cfg.image_token_index
    return vlm


def patches(name: str, x: dict) -> int:
    if name == "qwen2vl_7b":
        return int(x["image_grid_thw"].prod())
    n = x["pixel_values"].shape
    if name == "smolvlm":
        return n[1] * 729
    return (n[1] if name.startswith("llavanext") else 1) * 577


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--questions", type=int, default=200)
    args = ap.parse_args()
    bench = data.load_benchmark(args.data / "lmudata" / "ScienceQA_TEST.tsv")
    picks = torch.randperm(len(bench), generator=torch.Generator().manual_seed(0))[: args.questions].tolist()
    out = {}
    for name in models.HF_ID:
        vlm, tot = shell(name), [0, 0, 0]
        for i in picks:
            line = bench.iloc[i]
            x = vlm.process([vlm.prompt(vlm.question(line, "ScienceQA_TEST"))], [data.decode_image(line["image"])])
            vis = int((x["input_ids"] == vlm.image_token).sum())
            for j, v in enumerate((vis, x["input_ids"].numel() - vis, patches(name, x))):
                tot[j] += v
        out[name] = dict(zip(("visual", "text", "patches"), (t / len(picks) for t in tot)))
        print(name, out[name], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
