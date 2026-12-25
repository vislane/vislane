#!/usr/bin/env python3
"""Latency of a model, original or with lanes, on one GPU or on the CPU.

    python scripts/bench.py --model llava15_7b --run-dir out/runs/<name> --data <data> [--batch 1 8] [--device cpu --dtype bfloat16]

Times, on the same ScienceQA prompts for every run: the vision encoder with its
projector, the language model's prefill, one decoding step, and the time to the
first token; and records the peak memory of a GPU. Every number is the median over
the prompts of the median over the repetitions, with the GPU synchronized. Adds the
hardware to `bench.json`; without `variant.pt` the original model is timed.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import prepare  # noqa: E402

from vislane import data  # noqa: E402
from vislane.blocks import last_logits  # noqa: E402
from vislane.models import load  # noqa: E402


def clock(f, reps: int) -> tuple[float, object]:
    """Median milliseconds of f() over the repetitions, after one that is not counted."""
    wait = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    f()
    ts, out = [], None
    for _ in range(reps):
        out = None                                                   # its cache of keys and values serves the next one
        wait()
        t = time.perf_counter()
        out = f()
        wait()
        ts.append(1e3 * (time.perf_counter() - t))
    return st.median(ts), out


def hardware(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    names = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")] if Path("/proc/cpuinfo").exists() else []
    return f"{names[0] if names else platform.processor()}, {torch.get_num_threads()} threads"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", type=lambda s: getattr(torch, s))
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    vlm, gpu = load(args.model, device=args.device, dtype=args.dtype), args.device == "cuda"
    lanes = prepare(vlm, args.run_dir)
    bench = data.load_benchmark(args.data / "lmudata" / "ScienceQA_TEST.tsv")
    picks = torch.randperm(len(bench), generator=torch.Generator().manual_seed(1))[: args.prompts].tolist()
    seen = {}
    vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.update(call=(a, k)), with_kwargs=True)
    out = {"model": args.model, "torch": torch.__version__, "dtype": str(args.dtype),
           "weights_gb": torch.cuda.memory_allocated() / 1e9 if gpu else None, "batches": {}}
    for bs in args.batch:
        rows = []
        for i in picks:
            inp = vlm.eval_inputs([bench.iloc[i]] * bs, "ScienceQA_TEST")
            mask = inp["input_ids"] == vlm.image_token
            if lanes is not None:
                lanes.mask = mask
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            total, (z, first) = clock(lambda: last_logits(vlm.model, inp, 1, use_cache=True), args.reps)
            a, k = seen["call"]
            k = {x: v for x, v in k.items() if x not in ("past_key_values", "cache_position")}
            cache, nxt = first.past_key_values, z.argmax(-1)
            att = torch.cat([inp["attention_mask"], torch.ones_like(nxt)], 1)

            def step():
                cache.crop(inp["input_ids"].shape[1])
                return vlm.model(input_ids=nxt, attention_mask=att, past_key_values=cache, use_cache=True)
            decode = clock(step, args.reps)[0]
            z = first = cache = None                                 # one cache of keys and values in memory at a time
            prefill = clock(lambda: vlm.lm(*a, **k | {"use_cache": True}), args.reps)[0]
            rows.append({"image_tokens": int(mask[0].sum()), "text_tokens": int((~mask[0]).sum()), "first_token_ms": total,
                         "prefill_ms": prefill, "encoder_ms": total - prefill, "decode_ms": decode,
                         "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0})
        med = {k: st.median(r[k] for r in rows) for k in rows[0]}
        out["batches"][str(bs)] = med | {"rows": rows}
        print(f"batch {bs}: " + ", ".join(f"{k} {v:.1f}" for k, v in med.items()), flush=True)
        args.run_dir.mkdir(parents=True, exist_ok=True)
        path = args.run_dir / "bench.json"
        path.write_text(json.dumps((json.loads(path.read_text()) if path.exists() else {}) | {hardware(args.device): out}, indent=1))


if __name__ == "__main__":
    main()
