#!/usr/bin/env python3
"""How close compressed variants stay to the original model, on benchmark questions.

    python scripts/fidelity.py --model smolvlm --calib out/calib/<name> --data <data> --out out/fidelity/<name>.json \\
        --variants 0.25 0.15 0.15:skip 0.15:uniform

For every question: the KL divergence from the original model's distribution to
the variant's at the answer position, whether the chosen option stays the same,
and whether it is right. A variant is share[:menu][:uniform][:isotropic][:token | :attention][:w=0.2/0.8][:cap=0.2],
with the menus, widths and cap of compress.py; `enc:share` compresses the vision encoder instead of
the language model (its blocks must be in the calibration). One question at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrate import lane_tokens, solutions  # noqa: E402
from compress import CAP, MENUS, WIDTHS, size  # noqa: E402

from vislane import data  # noqa: E402
from vislane.blocks import blocks_of, last_logits  # noqa: E402
from vislane.budget import GRID, plan  # noqa: E402
from vislane.encoder import EncoderLanes  # noqa: E402
from vislane.lanes import Lanes  # noqa: E402
from vislane.models import load  # noqa: E402


class Variants:
    """The variants of the command line in one model: `info` holds each one's share, predicted loss and plan."""

    def __init__(self, vlm, args):
        self.info, cache = {}, {}
        blocks = blocks_of(vlm, ("enc", "lm"))
        self.lm = Lanes(vlm, blocks)
        self.enc = EncoderLanes(blocks) if any(s.startswith("enc:") for s in args.variants) else None
        for spec in args.variants:
            t0, flags = time.time(), spec.split(":")
            comp = "enc" if flags[0] == "enc" else "lm"
            share, flags = float(flags[1] if comp == "enc" else flags[0]), flags[2 if comp == "enc" else 1:]
            value = dict(f.split("=") for f in flags if "=" in f)
            widths = tuple(map(float, value["w"].split("/"))) if "w" in value else WIDTHS
            kind = "isotropic" in flags, next((r for r in ("token", "attention") if r in flags), "question")
            if kind not in cache:
                cache[kind] = solutions(args.calib, *kind)
            sols, text, salience = cache[kind]
            if comp == "enc" or args.tokens != "image":
                widths = (1.0,)                                      # nothing ranks these tokens
            menu = next((f for f in flags if f in MENUS), "all")
            chosen, loss, got = plan([b for b in blocks if b.comp == comp and b.key in sols], sols, share, text, widths,
                                     "uniform" in flags, args.window, cap=float(value.get("cap", CAP)), **{"ranks": GRID} | MENUS[menu])
            if comp == "enc":
                self.enc.add(spec, chosen, sols)
            else:
                self.lm.add(spec, chosen, sols, widths, salience)
            built = self.enc.variants[spec] if comp == "enc" else self.lm.variants[spec]["blocks"]
            dense = sum(b.linear(n).weight.numel() for b in blocks if b.comp == comp for n in (*b.inputs, b.output))
            self.info[spec] = {"share": got, "predicted_loss": loss, "stored": size(built) / dense, "widths": widths,
                               "plan": {k: [o.conf for o in c] for k, c in chosen.items()}}
            print(f"{spec:22s} share {got:.3f}, predicted loss {loss:.4f}, stored {size(built) / dense:.3f}, "
                  f"{time.time() - t0:.0f} s", flush=True)

    def select(self, spec: str | None) -> None:
        enc = spec is not None and spec.startswith("enc:")
        self.lm.select(None if enc else spec)
        if self.enc is not None:
            self.enc.select(spec if enc else None)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--benchmark", default="ScienceQA_TEST")
    ap.add_argument("--questions", type=int, default=1000)
    ap.add_argument("--tokens", choices=["image", "text", "all"], default="image")
    ap.add_argument("--window", type=int, default=729, help="tokens an encoder patch attends to")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", type=lambda s: getattr(torch, s))
    args = ap.parse_args()
    vlm = load(args.model, device=args.device, dtype=args.dtype)
    lanes = Variants(vlm, args)
    bench = data.load_benchmark(args.data / "lmudata" / f"{args.benchmark}.tsv")
    picks = torch.randperm(len(bench), generator=torch.Generator().manual_seed(0))[: args.questions].tolist()
    # an option's score sums the single tokens that write its letter: with a space before it, or without
    enc = lambda t: vlm.tokenizer.encode(t, add_special_tokens=False)[-1]
    forms = {c: sorted({enc(c), enc(" " + c), enc("Answer: " + c), enc("(" + c)}) for c in "ABCDEFGH"}
    assert len({t for f in forms.values() for t in f}) == sum(map(len, forms.values())), forms
    seen, res, t0 = {}, {}, time.time()
    vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.update(call=(a, k)), with_kwargs=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(picks):
        line = bench.iloc[i]
        inp = vlm.to(vlm.process([vlm.prompt(vlm.question(line, args.benchmark)) + vlm.lead], [data.decode_image(line["image"])]))
        lanes.lm.mask = lane_tokens(args.tokens, inp["input_ids"], vlm.image_token)
        opts = list(data.options(line))
        pick = lambda q: opts[max(range(len(opts)), key=lambda j: float(q[forms[opts[j]]].logsumexp(0)))]
        logp = lambda: last_logits(vlm.model, inp, 1)[0][0, -1].float().log_softmax(-1)
        lanes.select(None)
        ref = logp()
        a, k = seen["call"]
        rec = {"answer": line["answer"], "original": pick(ref)}
        for spec in args.variants:
            lanes.select(spec)
            if spec.startswith("enc:"):
                q = logp()
            else:                                                    # the encoder is unchanged: reuse its features
                q = vlm.head(vlm.lm(*a, **k).last_hidden_state[:, -1:])[0, -1].float().log_softmax(-1)
            rec[spec] = [pick(q), float((ref.exp() * (ref - q)).sum())]
        res[str(line["index"])] = rec
        if n % 25 == 24 or n == len(picks) - 1:
            args.out.write_text(json.dumps({"model": args.model, "calib": str(args.calib), "tokens": args.tokens,
                                            "benchmark": args.benchmark, "variants": lanes.info, "questions": res}))
            print(f"{n + 1}/{len(picks)} {(time.time() - t0) / (n + 1):.2f} s/question", flush=True)
    rows = list(res.values())
    hit = lambda r, s: (r[s] if s == "original" else r[s][0]) == r["answer"]
    print(f"original: accuracy {100 * sum(hit(r, 'original') for r in rows) / len(rows):.2f}")
    for s in args.variants:
        kl = sum(r[s][1] for r in rows) / len(rows)
        print(f"{s:22s} KL {kl:.4f}  same option {100 * sum(r[s][0] == r['original'] for r in rows) / len(rows):.1f}  "
              f"accuracy {100 * sum(hit(r, s) for r in rows) / len(rows):.2f}")


if __name__ == "__main__":
    main()
