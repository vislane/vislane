#!/usr/bin/env python3
"""Published numbers of the compared methods -> results/published/*.json, each with its source.

LSVD's comparison (its appendix table of FP16 low-rank results) and the tables of Ps2P are
parsed from the papers' LaTeX. The tables of ShortV, Op-Skip, VisionTrim and TRIO are read
from the text layer of the arXiv PDFs (`pdftotext -layout`), whose files are given on the
command line; every parsed row is printed for a check against the PDF.

    python scripts/extract_published.py lsvd|ps2p <main .tex file>
    python scripts/extract_published.py shortv|opskip|visiontrim|trio <paper.txt>
"""

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "published"
NUM = r"-?\d+(?:\.\d+)?"


def lsvd(tex: str) -> dict:
    end = tex.index(r"\label{tab:appx-svd-result}")
    block = tex[tex.rindex(r"\begin{table*}", 0, end): end]
    ratios = [int(x) for x in re.findall(r"rho_1\$?\s*[:=]\s*\$?\s*(\d+)", block)]
    names = {"SmolVLM": "smolvlm", "Qwen2-VL": "qwen2vl_7b", "LLaVA-v1.5": "llava15_7b"}
    rows, model, method = {}, None, None
    for line in block.splitlines():
        if line.lstrip().startswith("%"):                            # rows the authors commented out
            continue
        m = re.search(r"makecell\{([^\\}]*)\\\\\s*(\d+B)", line)
        if m:
            fam, size = m.group(1).strip(), m.group(2)
            model = names.get(fam) or {"7B": "llavanext_7b", "13B": "llavanext_13b"}[size]
        m = re.search(r"(SVD-LLM|QSVD-noQ|WSVD-noQ|LSVD-noQ|FP16)", line)
        if m:
            method = m.group(1)
        vals = [float(v) for v in re.findall(r"(\d+\.\d+)\\%", line)]
        if model and method and vals:
            rows.setdefault(model, {}).setdefault(method, []).extend(vals)
    out = {}
    for model, r in rows.items():
        o = {"original": {"scienceqa": r["FP16"][0], "seed": r["FP16"][1]}}
        for k in ("SVD-LLM", "QSVD-noQ", "WSVD-noQ", "LSVD-noQ"):
            v = r[k]
            assert len(v) == 11, (model, k, v)                       # five ratios on two benchmarks, and an average
            o[k] = {str(q): {"scienceqa": v[i], "seed": v[5 + i]} for i, q in enumerate(ratios[:5])}
        out[model] = o
    assert ratios[:5] == [90, 80, 70, 60, 50], ratios
    return {"source": "LSVD (arXiv:2606.00573v2), appendix table appx-svd-result, FP16, low rank only", "models": out}


def table(text: str, start: str, stop: str) -> list[str]:
    a = text.index(start)
    return text[a: text.index(stop, a + len(start))].splitlines()


def shortv(text: str) -> dict:
    cols = ["tflops", "ratio", "vqav2", "gqa", "seed", "mmmu", "mme_perception", "mmbench", "mmstar", "flickr"]
    out, model = {}, None
    a = text.index("Method                  TFLOPs")
    for line in text[a: text.index("Table 1. Comparison of various training-free", a)].splitlines():
        m = re.search(r"(LLaVA-(?:1\.5|NeXT)-\d+B)\s*$", line)
        if m:
            model = m.group(1)
        m = re.match(r"\s*(Vanilla|FastV|VTW|ShortV)\s*(\(.*?\))?\s+(" + NUM + r".*)$", line)
        if m and model:
            v = [float(x.rstrip("%")) for x in re.findall(NUM + "%?", m.group(3))][: len(cols)]
            out.setdefault(model, {})[m.group(1)] = dict(zip(cols, v))
    return {"source": "ShortV (arXiv:2504.00502v2, ICCV 2025), Table 1", "models": out}


def opskip(text: str) -> dict:
    cols = ["ratio", "gqa", "textvqa", "mme", "mmbench", "mmmu", "pope", "scienceqa", "ai2d", "ocrbench", "vizwiz", "retention"]
    out, model = {}, None
    for lines in (table(text, "Table 2: Main comparison", "two-layer FFNs"), table(text, "Table 9: Llava-Next comparison", "Therefore, VUM")):
        for line in lines:
            m = re.match(r"\s*(LLaVA-1\.5-7B|Qwen2\.5-VL-7B|Qwen3-VL-8B|LLaVA-NeXT)\s", line)
            if m:
                model = m.group(1)
            m = re.search(r"(Vanilla|VTW|ShortV|VSkip\+?|V2Drop|APET|Ours)\s*(\(.*?\))?\s+(\d+%.*)$", line)
            if m and model:
                v = [float(x.rstrip("%")) for x in re.findall(NUM + "%?", m.group(3))]
                assert len(v) == len(cols), line
                out.setdefault(model, {})[{"Ours": "Op-Skip"}.get(m.group(1), m.group(1))] = dict(zip(cols, v))
    return {"source": "Op-Skip (arXiv:2606.31903v1), Tables 2 and 9", "models": out}


def visiontrim(text: str) -> dict:
    out = {}
    cols = ["gqa", "mmbench", "mme", "pope", "scienceqa", "vqav2", "textvqa", "seed_all", "mmvet", "vizwiz", "retention"]
    tokens, rows = 576, {}
    for line in table(text, "Table 1: Comparison with other methods on LLaVA-1.5-7B", "This process is repeated"):
        m = re.search(r"Retain Averaged (\d+) Tokens", line)
        tokens = int(m.group(1)) if m else tokens
        m = re.match(r"\s*(Vanilla|SparseVLM|VisionZip|PDrop|VScan|Ours)\s+(.*)$", line)
        if m:
            v = [None if x in "–-" else float(x.rstrip("%")) for x in m.group(2).split()]
            assert len(v) == len(cols), line
            rows.setdefault({"Ours": "VisionTrim"}.get(m.group(1), m.group(1)), {})[str(tokens)] = dict(zip(cols, v))
    out["LLaVA-1.5-7B"] = rows
    # Table 2 prints the scores of a method on one line and its name on the next; its order is that of Table 1
    cols = ["gqa", "mmbench", "mme", "scienceqa", "textvqa", "pope"]
    tokens, vals = 2880, {}
    for line in table(text, "Vanilla    64.2 67.9 1842", "ViT and LLM"):
        m = re.search(r"Retain (\d+) Tokens \(↓ (?:77|88)", line)
        tokens = int(m.group(1)) if m else tokens
        v = re.match(r"(?:Vanilla)?\s*((?:\d+(?:\.\d+)?\s+){5}\d+(?:\.\d+)?)(?=\s|$)", line)
        x = dict(zip(cols, map(float, v.group(1).split()))) if v else {"mme": 0}
        if x["mme"] > 1000:                                          # else a line of the table beside it
            vals.setdefault(tokens, []).append(x)
    assert [len(v) for v in vals.values()] == [1, 4, 4], vals
    rows = {"Vanilla": {"2880": vals[2880][0]}}
    for t in (640, 320):
        for n, v in zip(("SparseVLM", "VisionZip", "PDrop", "VisionTrim"), vals[t]):
            rows.setdefault(n, {})[str(t)] = v
    out["LLaVA-NeXT-7B"] = rows
    return {"source": "VisionTrim (arXiv:2601.22674v3, ICLR 2026), Tables 1 and 2", "models": out}


def trio(text: str) -> dict:
    cols = ["gqa", "mmbench", "mmbench_cn", "mme", "pope", "scienceqa", "vqav2", "textvqa", "retention"]
    out = {}
    for model, start, stop, first in (("LLaVA-1.5-7B", "PERFORMANCE COMPARISON OF DIFFERENT TOKEN REDUCTION METHODS ON LL AVA-1.5-7B", "scheme: SCOPE-style", 576),
                                      ("LLaVA-NeXT-7B", "PERFORMANCE COMPARISON OF DIFFERENT TOKEN REDUCTION METHODS ON LL AVA-N E XT-7B", "TABLE III", 2880)):
        tokens, rows = first, {}
        for line in table(text.replace("P ERFORMANCE", "PERFORMANCE"), start, stop):
            m = re.search(r"Retain (\d+) Tokens", line)
            tokens = int(m.group(1)) if m else tokens
            m = re.match(r"\s*(?:Baseline |w/o VE|w/ VE)?\s*(Vanilla|FastV|PDrop|SparseVLM|DART|VisionZip|HoloV|SCOPE|CDPruner|TRIO \(Ours\))\s+"
                         r"(?:\S+’\d+|Ours|–)\s+(.*)$", line)
            if m:
                v = [float(x.rstrip("%")) for x in m.group(2).split()]
                assert len(v) == len(cols), line
                name = m.group(1).split()[0]
                if name == "TRIO" and first == 576 and str(tokens) not in rows.get("TRIO w/o VE", {}):
                    name = "TRIO w/o VE"                             # its version without the encoder's attention comes first
                rows.setdefault(name, {})[str(tokens)] = dict(zip(cols, v))
        out[model] = rows
    return {"source": "TRIO, first posted as PIO-FVLM (arXiv:2602.04657), Tables I and II", "models": out}


def ps2p(tex: str) -> dict:
    out = {}
    for model, label, first, cols in (
            ("LLaVA-1.5-7B", "tab:main_results", 576, ["gqa", "mmbench", "mme", "vqav2", "textvqa", "pope", "scienceqa", "retention"]),
            ("LLaVA-NeXT-7B", "tab:llava_next", 2880, ["gqa", "mmbench", "mme", "textvqa", "pope", "scienceqa", "retention"])):
        start = tex.index(label)
        tokens, rows = first, {}
        for row in tex[start: tex.index(r"\end{tabular", start)].split(r"\\"):
            m = re.search(r"Token budget (\d+)|textit\{(\d+) visual tokens", row)
            tokens = int(m.group(1) or m.group(2)) if m else tokens
            m = re.search(r"(Vanilla|FastV|PDrop|SparseVLM|VisionZip|VisPruner|wa|P \(Ours\)\})\s*&", row)
            if m and "&" in row and "Method" not in row:
                v = [float(x) for x in re.findall(NUM, re.sub(r"\\\w+", "", row[m.end() - 1:]))]
                assert len(v) == len(cols), row
                rows.setdefault({"wa": "Nuwa", "P (Ours)}": "Ps2P"}.get(m.group(1), m.group(1)), {})[str(tokens)] = dict(zip(cols, v))
        out[model] = rows
    return {"source": "Ps2P (arXiv:2612.32007v1), Tables 2 and 4; tokens: the mean number per layer", "models": out}


if __name__ == "__main__":
    name, path = sys.argv[1:3]
    res = globals()[name](Path(path).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for m, r in res["models"].items():
        print(m)
        for k, v in r.items():
            print("  ", k, v)
