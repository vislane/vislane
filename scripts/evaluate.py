#!/usr/bin/env python3
"""Accuracy of a model, original or with lanes, on a benchmark.

    python scripts/evaluate.py --model smolvlm --run-dir out/runs/<name> --benchmark ScienceQA_TEST ... --data <data>

The run directory holds `variant.pt` (written by scripts/compress.py); without
it the original model is evaluated. Two protocols:

    ScienceQA_TEST, SEEDBench_IMG     prompts, decoding and matching of LSVD's evaluators (VLMEvalKit)
    gqa, pope, mme, mmbench, scienceqa, seed     prompts and metrics of lmms-eval (vislane.lmms)

Every answer is appended to `<benchmark>.<shard>of<n>.jsonl` as it comes, so a
resubmitted job goes on where the last one stopped; the last shard to finish
writes `<benchmark>.json`. Only questions with the same number of tokens and the
same image layout share a batch: nothing is padded, and every row has as many visual tokens.
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from vislane import data, lmms
from vislane.blocks import blocks_of
from vislane.lanes import Lanes
from vislane.models import load


def read(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                rows[r["index"]] = r
            except json.JSONDecodeError:                       # a line cut by a killed job
                pass
    return rows


class Dropped:
    """The comparison without lanes: only the `keep` most salient visual tokens enter the language model."""

    def __init__(self, vlm, variant: dict):
        self.vlm, self.keep, self.w = vlm, variant["keep"], variant["salience"].float().to(vlm.device)

    def inputs(self, inp: dict) -> dict:
        x = self.vlm.embed(inp)
        s = (x.float() @ self.w).masked_fill(inp["input_ids"] != self.vlm.image_token, float("inf"))         # the text stays
        n = int((inp["input_ids"][0] != self.vlm.image_token).sum()) + self.keep
        kept = s.topk(min(n, s.shape[1]), dim=1).indices.sort(dim=1).values
        x = x.gather(1, kept[..., None].expand(-1, -1, x.shape[-1]))
        return {"inputs_embeds": x, "attention_mask": torch.ones(x.shape[:2], dtype=torch.long, device=x.device)}


def prepare(vlm, run_dir: Path) -> Lanes | Dropped | None:
    """Installs the run's lanes, if it has any."""
    if not (run_dir / "variant.pt").exists():
        return None
    variant = torch.load(run_dir / "variant.pt", weights_only=True)
    if "keep" in variant:
        return Dropped(vlm, variant)
    lanes = Lanes(vlm, blocks_of(vlm))
    lanes.load("run", variant)
    lanes.select("run")
    return lanes


@torch.no_grad()
def answer(vlm, lanes, inp: dict, max_new: int) -> list[str]:
    start = inp["input_ids"].shape[1]
    if isinstance(lanes, Dropped):
        inp, start = lanes.inputs(inp), 0                            # without input ids, only the new tokens are returned
    elif lanes is not None:
        lanes.mask = inp["input_ids"] == vlm.image_token
    out = vlm.model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=max_new,
                             pad_token_id=vlm.tokenizer.pad_token_id or vlm.tokenizer.eos_token_id)
    return vlm.tokenizer.batch_decode(out[:, start:], skip_special_tokens=True)


class Choice:
    """A VLMEvalKit file with LSVD's prompts."""

    def __init__(self, vlm, name, args):
        self.vlm, self.name = vlm, name
        self.rows = data.load_benchmark(args.data / "lmudata" / f"{name}.tsv")
        self.ids = [str(i) for i in self.rows["index"]]

    def inputs(self, vlm, i):
        line = self.rows.iloc[i]
        return vlm.process([vlm.prompt(vlm.question(line, self.name))], [data.decode_image(line["image"])])

    def record(self, i, text):
        line = self.rows.iloc[i]
        got = data.infer_choice(self.vlm.parse(text, self.name), data.options(line))
        return {"option": got, "answer": line["answer"], "hit": int(got == line["answer"])}

    def summary(self, rec):
        rec = list(rec.values())
        return {"questions": len(rec), "accuracy": 100 * sum(r["hit"] for r in rec) / len(rec),
                "unmatched": sum(r["option"] is None for r in rec)}


class Short:
    """A task of vislane.lmms."""

    def __init__(self, vlm, name, args):
        self.vlm, self.name = vlm, name
        self.rows = lmms.load_task(name, args.hub, args.data / "lmudata")
        self.ids = [r["id"] for r in self.rows]

    def inputs(self, vlm, i):
        return vlm.process([vlm.chat(self.rows[i]["question"])], [self.rows[i]["image"]()])

    def record(self, i, text):
        return {"answer": self.rows[i]["answer"], "hit": lmms._hit(self.name, self.rows[i], text)}

    def summary(self, rec):
        keep = [r for r in self.rows if r["id"] in rec]
        return lmms.score(self.name, keep, [rec[r["id"]]["text"] for r in keep])


class Batches:
    """Preprocesses questions in threads, a window at a time, and groups those of identical layout."""

    def __init__(self, vlm, task, todo, size, threads=12):
        self.vlm, self.task, self.todo, self.size = vlm, task, todo, size
        self.local, self.pool = threading.local(), ThreadPoolExecutor(threads)

    def _one(self, i):
        if not hasattr(self.local, "vlm"):                    # fast tokenizers are not thread-safe: one per thread
            v = copy.copy(self.vlm)
            v.processor = copy.deepcopy(self.vlm.processor)
            v.tokenizer = v.processor.tokenizer
            self.local.vlm = v
        x = {k: v for k, v in self.task.inputs(self.local.vlm, i).items() if torch.is_tensor(v)}
        free = "image_grid_thw" in x                          # Qwen2-VL: patches of all images in one long array
        shapes = tuple((k, x[k].shape[1:]) for k in sorted(x) if not (free and k == "pixel_values"))
        return i, x, (int((x["input_ids"] == self.vlm.image_token).sum()), shapes)

    def __iter__(self):
        window = max(8 * self.size, 64)
        ahead = None
        for s in range(0, len(self.todo) + window, window):
            now, ahead = ahead, [self.pool.submit(self._one, i) for i in self.todo[s:s + window]]
            groups = {}
            for f in now or []:
                i, x, key = f.result()
                groups.setdefault(key, []).append((i, x))
            for g in groups.values():
                for a in range(0, len(g), self.size):
                    part = g[a:a + self.size]
                    yield [i for i, _ in part], self.vlm.to({k: torch.cat([x[k] for _, x in part]) for k in part[0][1]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--benchmark", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", type=lambda s: getattr(torch, s))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=0, help="default: the model family's")
    ap.add_argument("--hub", type=Path, nargs="+", default=[], help="Hugging Face hub directories with the lmms-eval datasets")
    ap.add_argument("--limit", type=int, default=0, help="only the first questions (a smoke test)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    vlm = load(args.model, device=args.device, dtype=args.dtype)
    lanes = prepare(vlm, args.run_dir)
    for name in args.benchmark:
        evaluate(vlm, lanes, name, args)


def evaluate(vlm, lanes, name: str, args) -> None:
    """Answers the questions that have no answer yet, and scores the benchmark once every shard is complete."""
    out = args.run_dir / f"{name}.{args.shard}of{args.num_shards}.jsonl"
    done = read(out)
    task = (Choice if name in ("ScienceQA_TEST", "SEEDBench_IMG") else Short)(vlm, name, args)
    total = args.limit or len(task.ids)
    todo = [i for i in range(args.shard, total, args.num_shards) if task.ids[i] not in done]
    print(f"{name}: {len(todo)} questions to answer, {len(done)} already there", flush=True)
    if todo:
        max_new = args.max_new or vlm.max_new_tokens
        t0 = time.time()
        n = 0
        cut = out.exists() and not out.read_bytes().endswith(b"\n")   # the last line of a killed job
        with open(out, "a") as f:
            f.write("\n" * cut)
            for idx, inp in Batches(vlm, task, todo, args.batch):
                for i, text in zip(idx, answer(vlm, lanes, inp, max_new)):
                    f.write(json.dumps({"index": task.ids[i], "text": text} | task.record(i, text)) + "\n")
                f.flush()
                n += len(idx)
                if n == len(todo) or n // 500 > (n - len(idx)) // 500:
                    print(f"{n}/{len(todo)} {(time.time() - t0) / n:.3f} s/question", flush=True)
    rows = {}
    for p in args.run_dir.glob(f"{name}.*of{args.num_shards}.jsonl"):
        rows |= read(p)
    if len(rows) == total:
        res = {"benchmark": name} | task.summary(rows)
        (args.run_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
