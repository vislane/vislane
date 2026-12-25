#!/usr/bin/env python3
"""One summary per run, from its answers and those of the original model -> results/tables/runs/<run>.json.

    python scripts/summarize.py out/runs [out/fidelity [out/answers]]      (where the answers are; standard library only)

For every finished benchmark of a run: the scores that evaluate.py wrote, the
share of questions whose answer text is the original model's, the questions lost
and won against it, and the exact two-sided McNemar p-value. The original model of
a run `<hardware>-<model>-<calibration>-s<seed>-<variant>` is `<hardware>-dense-<model>`.
Fidelity files become results/tables/fidelity/<name>.json: per variant the mean KL divergence and its standard
error, the unchanged options, and the paired change of accuracy. Files of answers.py become
results/tables/answers/<name>.json.
"""

import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "tables" / "runs"


def answers(run: Path, bench: str) -> dict:
    rows = {}
    for p in sorted(run.glob(f"{bench}.*of*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
                rows[r["index"]] = r
            except ValueError:
                pass
    return rows


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    log = lambda k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
    return min(1.0, 2 * sum(math.exp(log(k)) for k in range(min(b, c) + 1)))


def fidelity(folder: Path) -> None:
    out = OUT.parent / "fidelity"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        q = list(d["questions"].values())
        n, res = len(q), {}
        for v, i in d["variants"].items():
            kl = [r[v][1] for r in q]
            mean = sum(kl) / n
            hit = [(r["original"] == r["answer"], r[v][0] == r["answer"]) for r in q]
            lost, won = sum(a and not b for a, b in hit), sum(b and not a for a, b in hit)
            res[v] = {"share": i["share"], "predicted_loss": i["predicted_loss"], "kl": mean,
                      "kl_se": math.sqrt(sum((k - mean) ** 2 for k in kl) / (n - 1) / n),
                      "same": 100 * sum(r[v][0] == r["original"] for r in q) / n,
                      "change": 100 * (won - lost) / n, "lost": lost, "won": won, "p": mcnemar(lost, won), "plan": i["plan"]}
        head = {k: d[k] for k in ("model", "calib", "tokens", "benchmark")}
        head |= {"questions": n, "original": 100 * sum(r["original"] == r["answer"] for r in q) / n}
        (out / f.name).write_text(json.dumps(head | {"variants": res}, indent=1))
        print(f.stem, n, {v: round(r["kl"], 3) for v, r in res.items()})


def drift(folder: Path) -> None:
    """The original model's own answers: per task and variant the KL divergence per token and the unchanged answers and tokens."""
    out = OUT.parent / "answers"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(folder.glob("*.json")):
        d, tasks = json.loads(f.read_text()), {}
        for t, rows in d["tasks"].items():
            n = sum(r["tokens"] for r in rows)
            tasks[t] = {"prompts": len(rows), "tokens": n / len(rows), "variants": {}}
            for v in d["variants"]:
                kl = [sum(r[v][0]) / r["tokens"] for r in rows]
                mean = sum(kl) / len(kl)
                tasks[t]["variants"][v] = {"kl": mean, "kl_se": math.sqrt(sum((k - mean) ** 2 for k in kl) / (len(kl) - 1) / len(kl)),
                                           "kl_median": sorted(kl)[len(kl) // 2], "same": 100 * sum(all(r[v][1]) for r in rows) / len(rows),
                                           "same_token": 100 * sum(sum(r[v][1]) for r in rows) / n}
        info = {v: {k: x for k, x in i.items() if k != "plan"} for v, i in d["variants"].items()}
        (out / f.name).write_text(json.dumps({"model": d["model"], "calib": d["calib"], "variants": info, "tasks": tasks}, indent=1))
        print(f.stem, {t: {v: round(r["same"], 1) for v, r in x["variants"].items()} for t, x in tasks.items()})


def main():
    if len(sys.argv) > 2:
        fidelity(Path(sys.argv[2]))
    if len(sys.argv) > 3:
        drift(Path(sys.argv[3]))
    runs = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    originals = {}
    for run in sorted(p for p in runs.iterdir() if p.is_dir()):
        parts = run.name.split("-")
        model = parts[2] if parts[1] == "dense" else parts[1]
        ref = runs / f"{parts[0]}-dense-{model}"
        out = {"run": run.name, "model": model, "benchmarks": {}}
        if (run / "config.json").exists():
            out |= json.loads((run / "config.json").read_text())
            if "plan" in out and "widths" not in out:                # runs made before lanes had several widths
                out |= {"widths": [1.0], "cap": None, "plan": {k: [c] for k, c in out["plan"].items()}}
        if (run / "bench.json").exists():
            out["latency"] = {h: {b: {k: v for k, v in r.items() if k != "rows"} for b, r in t["batches"].items()}
                              for h, t in json.loads((run / "bench.json").read_text()).items()}
        for f in sorted(run.glob("*.json")):
            if f.stem in ("config", "bench"):
                continue
            score = json.loads(f.read_text())
            if run != ref and (ref / f.name).exists():
                if (ref, f.stem) not in originals:
                    originals[ref, f.stem] = answers(ref, f.stem)
                a, b = originals[ref, f.stem], answers(run, f.stem)
                both = [(a[i], b[i]) for i in b if i in a]
                if len(both) == score["questions"]:
                    plain = lambda t: " ".join(t.lower().replace(".", " ").split())
                    lost, won = (sum(x["hit"] > y["hit"] for x, y in both), sum(x["hit"] < y["hit"] for x, y in both))
                    score |= {"same": 100 * sum(plain(x["text"]) == plain(y["text"]) for x, y in both) / len(both),
                              "lost": lost, "won": won, "p": mcnemar(lost, won)}
            out["benchmarks"][f.stem] = score
        if out["benchmarks"] or "latency" in out:
            (OUT / f"{run.name}.json").write_text(json.dumps(out, indent=1))
            print(run.name, {k: round(v.get("total", v.get("f1", v["accuracy"])), 2) for k, v in out["benchmarks"].items()})


if __name__ == "__main__":
    main()
