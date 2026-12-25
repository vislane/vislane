#!/usr/bin/env python3
"""Calibration of a model: second moments of its blocks, the salience of its visual tokens, and the closed forms.

    python scripts/calibrate.py moments  --model llava15_7b --data <data> --out out/calib/<name>
    python scripts/calibrate.py salience --out out/calib/<name>         (CPU)
    python scripts/calibrate.py solve    --out out/calib/<name>         (CPU; --shard/--num-shards to split)

`moments` runs one forward pass and `--draws` backward passes per sample. The
gradients are random sketches of the model's own output distribution (no labels)
at the positions of its own greedy answer; `--draws 0` backpropagates the
reference answers of ScienceQA instead, as LSVD does. Sources:

    general     images and first questions of LLaVA-1.5's instruction mixture (scripts/fetch_calibration.py)
    scienceqa   the ScienceQA training samples LSVD draws, in the benchmark's prompt

It also keeps every visual token as it enters the language model, the attention
it receives from the text in one layer, and its gradient energy in every block.
`salience` fits the energy to the others and cuts it by the rank of the tokens,
for lanes of several widths.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from vislane import data
from vislane.blocks import blocks_of
from vislane.models import load
from vislane.moments import Moments
from vislane.salience import DecoderAttention, EncoderAttention, energies, fit, later, parts, second_layer
from vislane.solve import Solution


def shards(run: Path, kind: str, ext: str = "pt") -> list[Path]:
    """The complete set of files {kind}_{i}of{n}.{ext} in a directory."""
    sets: dict[int, dict[int, Path]] = {}
    for p in run.glob(f"{kind}_*of*.{ext}"):
        i, n = p.name[len(kind) + 1: -len(ext) - 1].split("of")
        sets.setdefault(int(n), {})[int(i)] = p
    full = [[v[i] for i in range(n)] for n, v in sets.items() if len(v) == n]
    if len(full) != 1:
        raise SystemExit(f"{run}: {len(full)} complete sets of {kind} files ({ {n: len(v) for n, v in sets.items()} })")
    return full[0]


def lane_tokens(tokens: str, ids: torch.Tensor, image_token: int) -> torch.Tensor:
    """Mask of the tokens that take the lane: the image tokens; for the ablations the text tokens, or all."""
    vis = ids == image_token
    return {"image": vis, "text": ~vis, "all": torch.ones_like(vis)}[tokens]


def cmd_moments(args):
    out = args.out / f"moments_{args.shard}of{args.num_shards}.pt"
    if out.exists():
        return print(f"{out} exists")
    vlm = load(args.model, device=args.device, dtype=args.dtype)
    image = args.tokens == "image"
    m = Moments(blocks_of(vlm, args.comps), vlm.lm if image else None, temper=args.temper, device=args.sums, scale=args.scale)
    second = second_layer(len(vlm.lm.layers))
    scores = {"attention": EncoderAttention(vlm), "decoder": DecoderAttention(vlm), "a": DecoderAttention(vlm, second)} if image else {}
    if args.source == "general":
        rows = data.instruction_rows(args.data / "llava665k", args.samples, args.seed)
    else:
        rows = data.calibration_rows(args.data / "scienceqa", args.samples, args.seed)
    rows = rows[args.shard::args.num_shards]
    gen = torch.Generator().manual_seed(1000 * args.seed + args.shard)
    t0, text, answers = time.time(), 0, 0
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i, row in enumerate(rows):
        k = 1
        if args.source != "scienceqa":
            inp, k = vlm.respond(row["prompt"], row["image"], args.answer_tokens)
        else:
            inp = vlm.prompt_inputs(row) if args.draws else vlm.calib_inputs(row)
        lane = lane_tokens(args.tokens, inp["input_ids"], vlm.image_token)
        text += int((~lane).sum())
        answers += k
        if image:                                                    # the answer is not part of the prompt
            for s in (scores["decoder"], scores["a"]):
                s.mask, s.last = lane, inp["input_ids"].shape[1] - k
        val = m.step(vlm.model, inp, lane, draws=args.draws, positions=k, generator=gen)
        if image:
            m.rows[-1] |= {n: (s.features.half() if n == "a" else s.values.float()).cpu() for n, s in scores.items()}
        if i % 32 == 0 or i == len(rows) - 1:
            print(f"{i + 1}/{len(rows)} {'entropy' if args.draws else 'loss'} {val:.3f} at {k} positions, "
                  f"{(time.time() - t0) / (i + 1):.2f} s/sample", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if image:
        torch.save({"names": m.names, "second": second, "rows": m.rows}, args.out / f"tokens_{args.shard}of{args.num_shards}.pt")
    tmp = out.with_suffix(".tmp")
    torch.save(m.close() | {"text": text}, tmp)
    tmp.rename(out)
    info = {k: (str(v) if isinstance(v, (Path, torch.dtype)) else v) for k, v in vars(args).items()}
    info |= {"seconds": time.time() - t0, "answer_positions": answers, "repeated_passes": m.repeats,
             "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if args.device == "cuda" else None}
    (args.out / f"moments_{args.shard}of{args.num_shards}.json").write_text(json.dumps(info, indent=1))


def cmd_salience(args):
    out = args.out / "salience.pt"
    if out.exists():
        return print(f"{out} exists")
    sets, t0 = [torch.load(p, weights_only=True, mmap=True) for p in shards(args.out, "tokens")], time.time()
    names, rows, second = sets[0]["names"], [r for s in sets for r in s["rows"]], sets[0]["second"]
    place = lambda key: (int(key.split(".")[1]), key.split(".")[2])
    after = torch.tensor([later(*place(key), second) for key, _ in names])
    (w, blind), (w1, first), (w2, again) = (fit(rows, f, u, args.ridge) for f, u in ((("x",), None), (("x",), ~after), (("x", "a"), after)))
    d = len(w)
    saved = {"token": {"w": w.float()}, "question": {"w": w1.float(), "layer": second, "w_x": w2[:d].float(), "w_a": w2[d:].float()},
             "attention": "attention"}
    heuristics = {"attention": [r["attention"] for r in rows], "decoder": [r["decoder"] for r in rows],
                  "norm": [r["x"].float().norm(dim=1) for r in rows]}
    found = {}                                                       # energy found by each ranking, the blocks counting the same
    for where, used, ranks in (("all", None, {"token": blind}), ("after", after, {"token": blind, "question": again})):
        e = energies(rows, used)
        for n, scores in (ranks | heuristics | {"oracle": e}).items():
            f = found.setdefault(where, {})[n] = parts([{"e": v[None]} for v in e], scores)[0].cumsum(0).tolist()
            print(f"{'every block' if used is None else f'from layer {second}':14s} {n:10s} energy in the top 1, 2, 5, 10, 20, 50 % of "
                  "the tokens: " + " ".join(f"{100 * f[q - 1]:5.1f}" for q in (1, 2, 5, 10, 20, 50)), flush=True)
    cut = {n: {key: {} for key, _ in names} for n in saved}
    both = torch.where(after[:, None], parts(rows, again), parts(rows, first))
    for n, table in (("token", parts(rows, blind)), ("question", both), ("attention", parts(rows, heuristics["attention"]))):
        for (key, kind), p in zip(names, table):
            cut[n][key][kind] = p
    torch.save({"salience": saved, "parts": cut, "found": found, "prompts": len(rows)}, out)
    print(f"salience of {len(rows)} prompts in {time.time() - t0:.0f} s", flush=True)


def cmd_solve(args):
    name = "solved" + ("-isotropic" if args.isotropic else "")
    out = args.out / f"{name}_{args.shard}of{args.num_shards}.pt"
    if out.exists():
        return print(f"{out} exists")
    parts = [torch.load(p, weights_only=True, mmap=True) for p in shards(args.out, "moments")]
    n, draws, text = (sum(p[k] for p in parts) for k in ("samples", "draws", "text"))
    keys = list(parts[0]["blocks"])[args.shard::args.num_shards]
    blocks = {}
    if args.isotropic:                                               # the only step that needs the weights
        blocks = {b.key: b for b in blocks_of(load(args.model, dtype=args.dtype), ("enc", "lm"))}
    sols, t0 = {}, time.time()
    for key in keys:
        t = time.time()
        rows = [p["blocks"][key] for p in parts]
        st = {k: sum(r[k] if k == "n" else r[k].double() for r in rows) for k in rows[0]}
        b = blocks.get(key)
        s = Solution(st, n, draws, damp=args.damp, isotropic=args.isotropic,
                     grams=(b.gram(), b.gram(b.inputs[1:]) if b.reads_text else None) if b else None)
        sols[key] = s.state()
        d = len(s.mx)
        show = lambda c: " ".join(f"{float(c[int(q * d)]):.1e}" for q in (0, 1 / 32, 1 / 16, 1 / 8, 1 / 4))
        print(f"{key:12s} loss at rank 0, d/32, d/16, d/8, d/4:  in {show(s.tail_in)}  out {show(s.tail_out)}  "
              f"surrogate {show(s.tail_sur)}  {time.time() - t:.0f} s", flush=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"text": text / n, "blocks": sols}, tmp)
    tmp.rename(out)
    print(f"solved {len(sols)} blocks in {time.time() - t0:.0f} s", flush=True)


def solutions(calib: Path, isotropic: bool = False, rank: str = "question") -> tuple[dict[str, Solution], float, dict | str | None]:
    """The solved blocks of a calibration directory, the text tokens per sample, and what ranks the visual tokens (None
    if the calibration was not made on them): the fitted salience, "question" with its second ranking and "token"
    without, or "attention", received in the encoder."""
    out, text = {}, 0.0
    for p in shards(calib, "solved" + ("-isotropic" if isotropic else "")):
        part = torch.load(p, weights_only=True, mmap=True)
        text = part["text"]
        out |= {k: Solution.from_state(v) for k, v in part["blocks"].items()}
    if not (calib / "salience.pt").exists():
        return out, text, None
    s = torch.load(calib / "salience.pt", weights_only=True)
    for k, v in out.items():
        v.parts = s["parts"][rank].get(k)                            # the encoder's blocks have none
    return out, text, s["salience"][rank]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["moments", "salience", "solve"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--source", choices=["general", "scienceqa"], default="general")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--temper", type=float, default=0.5, help="weight of a prompt: its gradient energy to the power -temper")
    ap.add_argument("--answer-tokens", type=int, default=32, help="longest answer of the model's own")
    ap.add_argument("--tokens", choices=["image", "text", "all"], default="image")
    ap.add_argument("--comps", nargs="+", default=["lm"], help="lm, enc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--damp", type=float, default=1e-4)
    ap.add_argument("--ridge", type=float, default=0.1, help="salience: ridge, as a part of the mean variance")
    ap.add_argument("--isotropic", action="store_true", help="solve: subspaces from the activations only (ablation)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", type=lambda s: getattr(torch, s))
    ap.add_argument("--scale", type=float, default=1.0, help="moments: scale of the signal in the backward pass, 1024 for float16")
    ap.add_argument("--sums", help="moments: device of the sums, for example cpu on a small card")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.cmd != "moments":                                        # on the CPU
        torch.set_flush_denormal(True)                               # subnormal numbers slow LAPACK 60 times
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
