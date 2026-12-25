#!/usr/bin/env python3
"""Figures of the paper, from results/ -> paper/figures/*.pdf. Missing data: figure skipped."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from vislane.cost import MODELS  # noqa: E402

RES, OUT = ROOT / "results" / "tables", ROOT / "paper" / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#dddddd"
BLUE, DARK, PALE, ORANGE, GRAY = "#257de0", "#154a88", "#8dbcf0", "#f47230", "#b4b4b4"
NAMES = {"smolvlm": "SmolVLM-2B", "qwen2vl_7b": "Qwen2-VL-7B", "llava15_7b": "LLaVA-1.5-7B", "llavanext_7b": "LLaVA-NeXT-7B",
         "llavanext_13b": "LLaVA-NeXT-13B"}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": SOFT, "axes.linewidth": 0.6,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
load = lambda p: json.loads(Path(p).read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def work():
    """Where the computation of a prompt goes, five models."""
    tok = load(RES / "tokens.json")
    parts = [("vision encoder", GRAY, INK), ("language model, visual tokens: Q/K/V", DARK, "white"),
             ("language model, visual tokens: the rest", PALE, INK), ("language model, text tokens", ORANGE, INK)]
    fig, ax = plt.subplots(figsize=(5.2, 1.75))
    for i, m in enumerate(NAMES):
        lm, enc, proj = MODELS[m]
        t = tok[m]
        p = lm.prompt(t["visual"], t["text"])
        qkv = lm.layers * t["visual"] * lm.e * (lm.q + 2 * lm.kv)
        v = [enc.image(t["patches"]) + t["visual"] * proj, qkv, p["visual"] - qkv, p["text"]]
        left = 0.0
        for (_, c, ink), x in zip(parts, (100 * x / sum(v) for x in v)):
            ax.barh(i, x, left=left, height=0.62, color=c, edgecolor="white", linewidth=1.2)
            if x >= 5.5:
                ax.text(left + x / 2, i, f"{x:.0f}", ha="center", va="center", color=ink, fontsize=7.5)
            left += x
    ax.set_yticks(range(len(NAMES)), NAMES.values(), color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the MACs of a prompt (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in parts]
    ax.legend(h, [n for n, _, _ in parts], loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, handlelength=1.0, handleheight=0.9,
              columnspacing=1.6, fontsize=7.5)
    save(fig, "work")


def pareto():
    """Kept score against the language model's cost, both LLaVA models."""
    pts = load(RES / "pareto.json")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.35), sharey=True)
    mark = {"VTW": "v", "ShortV": "s", "V2Drop": "D", "APET": "P", "VSkip+": "X", "Op-Skip": "p", "SparseVLM": "<", "PDrop": ">",
            "VisionZip": "^", "VScan": "h", "HoloV": "H", "TRIO": "d", "Ps2P": "*", "VisionTrim": "o"}
    label = {"PDrop": "PyramidDrop", "VSkip+": "V-Skip+", "V2Drop": "V$^2$Drop", "Ps2P": "Ps$^2$P"}
    for ax, (m, title) in zip(axes, (("llava15_7b", "LLaVA-1.5-7B"), ("llavanext_7b", "LLaVA-NeXT-7B"))):
        by = {}
        for n, c, k in pts[m]:
            by.setdefault(n, []).append((c, k))
        for n, p in by.items():
            x, y = zip(*sorted(p))
            if n == "VisLane":
                ax.plot(x, y, color=BLUE, lw=1.6, marker="o", ms=4.6, mec="white", mew=0.7, zorder=5, label="VisLane")
            else:
                near = n in ("VisionTrim", "Ps2P")                   # the closest ones, named beside the curve
                ax.plot(x, y, color=INK if near else GRAY, lw=0.9 if near else 0.7, marker=mark[n], ms=6 if n == "Ps2P" else 4.2,
                        mfc=INK if near else "#8a8a8a", mec="white", mew=0.5, zorder=4 if near else 3, label=label.get(n, n))
                if near:
                    end = {"llava15_7b": (5, -6), "llavanext_7b": (-4, 6)}[m]                      # clear of VisLane's curve
                    at, off = ((x[0], y[0]), (-6, -11)) if n == "Ps2P" else ((x[-1], y[-1]), end)
                    ax.annotate(label.get(n, n), at, xytext=off, textcoords="offset points", va="center", fontsize=6.5, color=INK)
        ax.axhline(100, color=SOFT, lw=0.8, ls=(0, (6, 4)), zorder=1)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("language-model cost (% of the original)")
        ax.set_xlim(3, 82)
        ax.set_ylim(84, 102)
        ax.set_yticks((85, 90, 95, 100))
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.tick_params(length=2)
    axes[0].set_ylabel("score kept (%, mean of six benchmarks)")
    h, l = max((a.get_legend_handles_labels() for a in axes), key=lambda t: len(t[1]))
    if "VisLane" in l:
        i = l.index("VisLane")
        h, l = [h[i]] + h[:i] + h[i + 1:], [l[i]] + l[:i] + l[i + 1:]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.52, 0.98), ncol=6, fontsize=7, handlelength=1.6, columnspacing=1.1)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "pareto")


def choice():
    """Work kept in every block for every group of tokens, one budget."""
    import numpy as np
    from matplotlib.colors import LogNorm
    p = next(iter(sorted((RES / "runs").glob("*-llava15_7b-general-s0-0.1.json"))), None)
    if p is None:
        return print("choice: data missing")
    r, lm = load(p), MODELS["llava15_7b"][0]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 2.0), sharex=True)
    for ax, kind, title in zip(axes, ("attn", "ffn"), ("attention", "feed-forward")):
        full = lm.block(kind, {"mode": "dense"}, 1, 636)
        z = np.array([[100 * lm.block(kind, c, 1, 636) / full for c in r["plan"][f"lm.{l}.{kind}"]] for l in range(lm.layers)]).T
        im = ax.imshow(np.maximum(z, 0.1), aspect="auto", cmap="Blues", norm=LogNorm(0.1, 100), interpolation="none")
        ax.set_yticks(range(len(r["widths"])), [f"{100 * w:.0f}%" for w in r["widths"]], color=INK, fontsize=7)
        ax.set_ylabel(title, fontsize=8)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks([x - 0.5 for x in range(1, lm.layers)], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(r["widths"]))], minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="minor", length=0)
    axes[1].set_xlabel("layer")
    c = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.035, ticks=[0.1, 1, 10, 100])
    c.ax.set_yticklabels(["$\\leq$0.1", "1", "10", "100"], fontsize=7)
    c.set_label("work kept (%)", fontsize=7.5)
    c.outline.set_visible(False)
    save(fig, "choice")


def salience():
    """Part of the gradient energy found by several rankings of the visual tokens, LLaVA-1.5-7B."""
    p = RES / "widths" / "llava15_7b-general-s0.json"
    if not p.exists():
        return print("salience: data missing")
    found = load(p)["found"]
    style = {"oracle": (GRAY, "oracle", (0, (4, 2))), "question": (DARK, "fitted on token and question", "-"), "token": (BLUE, "fitted on token", "-"),
             "attention": (ORANGE, "attention of the class token", "-"), "decoder": ("#8a5a2b", "attention in language-model layer 2", (0, (1, 1))),
             "norm": (SOFT, "norm of the token", (0, (5, 1, 1, 1)))}
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0), sharey=True)
    for ax, (where, title) in zip(axes, (("all", "all blocks"), ("after", "blocks after the second ranking"))):
        for k, (c, name, ls) in style.items():
            if k in found[where]:
                ax.plot(range(1, 101), [100 * v for v in found[where][k]], color=c, ls=ls, lw=1.8 if k in ("token", "question") else 1.1, label=name)
        ax.set_xscale("log")
        ax.set_xticks((1, 5, 20, 50, 100), ("1", "5", "20", "50", "100"))
        ax.minorticks_off()
        ax.set_xlim(1, 100)
        ax.set_ylim(0, 101)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("visual tokens, highest rank first (%)")
        ax.grid(color=GRID, lw=0.5)
        ax.tick_params(length=2)
    axes[0].set_ylabel("energy found (%)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, fontsize=7.2, handlelength=2.0, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "salience")


def maps():
    """Photographs, the gradient energy of an answer, and the salience of their tokens."""
    import numpy as np
    from PIL import Image
    p = RES / "maps.json"
    if not p.exists():
        return print("maps: data missing")
    d = [r for r in load(p) if r["question"] in ("What color are its eyes?", "Where is the spoon?", "What is happening in the picture?")]
    fig, axes = plt.subplots(3, len(d), figsize=(4.4, 4.45))
    for col, r in enumerate(d):
        im = Image.open(ROOT / "results" / "photos" / r["image"]).convert("RGB")
        n = max(im.size)
        square = Image.new("RGB", (n, n), (122, 116, 104))
        square.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
        axes[0, col].imshow(square.resize((480, 480), Image.LANCZOS), interpolation="none")
        axes[0, col].set_title(f"{textwrap.fill(r['question'], 26)}\n\u201c{r['answer']}\u201d", fontsize=7.5)
        for row, z in ((1, np.log10(np.array(r["energy"]) + 1e-12)), (2, np.array(r["salience"]))):
            axes[row, col].imshow(z.reshape(24, 24), cmap="Blues", vmin=np.quantile(z, 0.05), vmax=np.quantile(z, 0.995), interpolation="none")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    for ax, name in zip(axes[:, 0], ("photograph", "energy of the answer (log)", "fitted salience")):
        ax.set_ylabel(name, fontsize=8)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save(fig, "maps")


if __name__ == "__main__":
    for f in (work, pareto, choice, salience, maps):
        f()
