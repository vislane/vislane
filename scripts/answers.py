#!/usr/bin/env python3
"""How far compressed variants drift from the original model along its own answers, on benchmark prompts.

    python scripts/answers.py --model llava15_7b --calib out/calib/<name> --data <data> --hub <hub> \\
        --out out/answers/<name>.json --tasks gqa pope textvqa --variants 0.25 0.15 0.1

The original model answers random questions of each task greedily, with at most --tokens-out tokens; the task
`describe` asks it to describe the images of POPE (COCO val2014) in detail. Every variant reads the same prompt and
answer. At each token of the answer we record the KL divergence from the original model's distribution and whether the
most probable token stays the same; if it does at every token, the variant's own greedy answer is the same.
Variants are written as for fidelity.py. No reference answers are used. The file is saved every few questions, and a
second run with the same options goes on where the first one stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import lane_tokens  # noqa: E402
from fidelity import Variants  # noqa: E402

from vislane import lmms  # noqa: E402
from vislane.blocks import last_logits  # noqa: E402
from vislane.models import load  # noqa: E402


def resume(path: Path, args) -> dict[str, list]:
    """The records an earlier run with the same options left in its file."""
    if not path.exists():
        return {}
    old = json.loads(path.read_text())
    if (old["model"], old["calib"], old["tokens_out"], set(old["variants"])) != (args.model, str(args.calib), args.tokens_out, set(args.variants)):
        raise SystemExit(f"{path} was made with other options")
    return old["tasks"]


def save(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.rename(path)


def prompts(task: str, args) -> list[tuple[str, str, object]]:
    """[(id, prompt, image loader)]: random questions, or one description per image."""
    rows = lmms.load_task("pope" if task == "describe" else task, args.hub, args.data / "lmudata")
    if task == "describe":
        images = {r["source"]: r["image"] for r in rows}             # 18 questions share an image
        rows = [{"id": k, "question": "Describe this image in detail.", "image": v} for k, v in sorted(images.items())]
    pick = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))[: args.questions].tolist()
    return [(str(rows[i]["id"]), rows[i]["question"], rows[i]["image"]) for i in pick]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--hub", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--questions", type=int, default=500)
    ap.add_argument("--tokens-out", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", type=lambda s: getattr(torch, s))
    ap.set_defaults(window=0, tokens="image")
    args = ap.parse_args()
    vlm = load(args.model, device=args.device, dtype=args.dtype)
    lanes, tasks, t0, seen = Variants(vlm, args), resume(args.out, args), time.time(), {}
    vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.update(call=(a, k)), with_kwargs=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write = lambda: save(args.out, {"model": args.model, "calib": str(args.calib), "tokens_out": args.tokens_out,
                                    "variants": lanes.info, "tasks": tasks})
    for task in args.tasks:
        rows = tasks.setdefault(task, [])
        done = {r["id"] for r in rows}
        for name, question, image in prompts(task, args):
            if name in done:
                continue
            lanes.select(None)
            lanes.lm.mask = None
            inp, k = vlm.respond(question, image(), args.tokens_out)
            lanes.lm.mask = lane_tokens("image", inp["input_ids"], vlm.image_token)
            ref = last_logits(vlm.model, inp, k)[0][0].float().log_softmax(-1)
            a, kw = seen["call"]                                     # the encoder is unchanged: reuse its features
            rec = {"id": name, "tokens": k}
            for spec in args.variants:
                lanes.select(spec)
                q = vlm.model.lm_head(vlm.lm(*a, **kw).last_hidden_state[:, -k:])[0].float().log_softmax(-1)
                rec[spec] = [[round(float(v), 6) for v in (ref.exp() * (ref - q)).sum(-1)], (q.argmax(-1) == ref.argmax(-1)).int().tolist()]
            rows.append(rec)
            if len(rows) % 10 == 0:
                write()
                print(f"{task} {len(rows)}, {time.time() - t0:.0f} s", flush=True)
        write()
        for s in args.variants:
            kl = sorted(sum(r[s][0]) / r["tokens"] for r in rows)
            print(f"{task:10s} {s:26s} KL per token: mean {sum(kl) / len(kl):.4f}, median {kl[len(kl) // 2]:.5f}; "
                  f"same answer {100 * sum(all(r[s][1]) for r in rows) / len(rows):.1f} %, "
                  f"same token {100 * sum(sum(r[s][1]) for r in rows) / sum(r['tokens'] for r in rows):.2f} %", flush=True)


if __name__ == "__main__":
    main()
