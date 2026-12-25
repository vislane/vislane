"""Costs of the replacements, and the allocation of one compute budget over the blocks and the groups of tokens."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .blocks import Block
from .solve import Group, Solution

GRID = (0, 4, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024,
        1280, 1536, 2048, 2560, 3072)


@dataclass
class Option:
    """A configuration of one block for one group of tokens: its MACs and predicted loss per calibration sample.

    conf: {"mode": "dense"}
          {"mode": "fact", "r_in": rank or None, "r_out": rank or None}     None: that projection stays dense
          {"mode": "sur", "r": rank, "r_kv": rank or None}                  0: skipped; r_kv for keys and values
    """
    cost: float
    loss: float
    conf: dict = field(default_factory=dict)


def sizes(b: Block, conf: dict) -> dict[str, int]:
    """Weights of the factors a configuration uses, by kind: in, kv, out, sur."""
    d, wide = b.d, sum(b.widths)
    out = {}
    if conf["mode"] == "sur":
        out["sur"] = 2 * conf["r"] * d
        if conf["r_kv"] is not None:
            out["kv"] = conf["r_kv"] * (d + wide - b.widths[0])
    elif conf["mode"] == "fact":
        if conf["r_in"] is not None:
            out["in"] = conf["r_in"] * (d + wide)
        if conf["r_out"] is not None:
            out["out"] = conf["r_out"] * (b.hidden + d)
    return out


def stored(b: Block, chosen: list[Option]) -> int:
    """Weights a block's factors take in memory: every kind once, at its largest rank."""
    every = [sizes(b, o.conf) for o in chosen]
    return sum(max(s.get(k, 0) for s in every) for k in ("in", "kv", "out", "sur"))


def options(b: Block, s: Solution, total: float, group: Group | None = None, surrogate: bool = True, factorize: bool = True,
            ranks: tuple[int, ...] = GRID, cap: float | None = None) -> list[Option]:
    """Every configuration of a block for a group of tokens (all by default); the first is the dense one.

    total: tokens a visual query attends to. ranks=(0,) leaves two choices, dense
    or skipped: the search space of the layer-skipping methods. cap: the largest
    size of the factors, as a part of the block's weights.
    """
    group = group or Group(s.tokens, 1.0, 1.0, 1.0)
    d, wide, hidden, n = b.d, sum(b.widths), b.hidden, group.tokens
    attend = 2 * total * hidden if b.kind == "attn" else 0.0
    dense_in, dense_out = d * wide, hidden * d
    out = [Option(n * (dense_in + dense_out + attend), 0.0, {"mode": "dense"})]
    if factorize:
        ins = [(None, dense_in, 0.0)] + [(r, r * (d + wide), group.inputs * float(s.tail_in[r])) for r in ranks
                                         if 0 < r <= d and r * (d + wide) < dense_in]
        outs = [(None, dense_out, 0.0)] + [(r, r * (hidden + d), group.out * float(s.tail_out[r])) for r in ranks
                                           if 0 < r <= d and r * (hidden + d) < dense_out]
        out += [Option(n * (ci + co + attend), li + lo, {"mode": "fact", "r_in": ri, "r_out": ro})
                for ri, ci, li in ins for ro, co, lo in outs if ri is not None or ro is not None]
    if surrogate:
        keep = [(None, 0.0, 0.0)]                                    # what the block must still compute
        if b.reads_text:
            kv = wide - b.widths[0]
            keep = [(None, d * kv, 0.0)] + [(r, r * (d + kv), group.kv * float(s.tail_kv[r])) for r in ranks
                                            if factorize and r <= d and r * (d + kv) < d * kv]
        out += [Option(n * (ck + 2 * r * d), lk + group.out * float(s.tail_sur[r]), {"mode": "sur", "r": r, "r_kv": rk})
                for rk, ck, lk in keep for r in ranks if r <= d]
    if cap is not None:
        out = [o for o in out if sum(sizes(b, o.conf).values()) <= cap * (dense_in + dense_out)]
    return out


def front(opts: list[Option]) -> list[Option]:
    """The options that no cheaper or equally cheap one beats, cheapest first."""
    out, low = [], float("inf")
    for o in sorted(opts, key=lambda o: (o.cost, o.loss)):
        if o.loss < low:
            out.append(o)
            low = o.loss
    return out


def hull(opts: list[Option]) -> list[Option]:
    """Lower convex hull of loss against cost, from the most expensive option to the cheapest."""
    h: list[Option] = []
    for o in front(opts):
        while len(h) >= 2 and (h[-1].loss - h[-2].loss) * (o.cost - h[-2].cost) >= \
                (o.loss - h[-2].loss) * (h[-1].cost - h[-2].cost):
            h.pop()
        h.append(o)
    return h[::-1]


def allocate(hulls: dict, budget: float) -> dict:
    """Walks down the hulls, cheapest loss per saved MAC first, until the cost fits the budget."""
    pos = {k: 0 for k in hulls}
    cost = sum(h[0].cost for h in hulls.values())
    steps = sorted(((h[i].loss - h[i - 1].loss) / (h[i - 1].cost - h[i].cost), k, i)
                   for k, h in hulls.items() for i in range(1, len(h)))
    for _, k, i in steps:
        if cost <= budget:
            break
        cost += hulls[k][i].cost - hulls[k][i - 1].cost
        pos[k] = i
    return {k: hulls[k][i] for k, i in pos.items()}


def exact(units: list[list[Option]], budget: float) -> list[Option]:
    """The options of least total loss, one per unit, that fit the budget (the cheapest ones if none do)."""
    picks: list[tuple[Option, ...]] = [()]
    cost = loss = torch.zeros(1, dtype=torch.float64)
    for opts in map(front, units):
        c, l = (torch.tensor([getattr(o, k) for o in opts], dtype=torch.float64) for k in ("cost", "loss"))
        cost, loss = (cost[:, None] + c).flatten(), (loss[:, None] + l).flatten()
        order = cost.argsort(stable=True)
        best = loss[order].cummin(0).values
        keep = order[torch.cat([best.new_ones(1, dtype=torch.bool), best[1:] < best[:-1]])]       # the front of the sums
        picks = [picks[i // len(opts)] + (opts[i % len(opts)],) for i in keep.tolist()]
        cost, loss = cost[keep], loss[keep]
    fits = int((cost <= budget * (1 + 1e-12)).sum())
    return list(picks[max(fits, 1) - 1])


def plan(blocks: list[Block], sols: dict[str, Solution], share: float, text: float, fractions: tuple[float, ...] = (1.0,),
         uniform: bool = False, window: float = 0, **kw) -> tuple[dict[str, list[Option]], float, float]:
    """Configurations that keep `share` of the blocks' visual work: per block, one for every group of tokens.

    text: text tokens per prompt; fractions: the groups, most salient tokens first;
    uniform: the same share in every block, instead of one budget over them;
    window: tokens an encoder patch attends to.
    Returns the options, their total predicted loss and the share obtained.
    """
    units = {}
    for b in blocks:
        s = sols[b.key]
        for g, part in enumerate(s.groups(fractions)):
            units[b.key, g] = options(b, s, window if b.comp == "enc" else s.tokens + text, part, **kw)
    dense = {k: o[0].cost for k, o in units.items()}
    ids = range(len(fractions))
    if uniform:
        chosen = {b.key: exact([units[b.key, g] for g in ids], share * sum(dense[b.key, g] for g in ids)) for b in blocks}
    else:
        got = allocate({k: hull(o) for k, o in units.items()}, share * sum(dense.values()))
        chosen = {b.key: [got[b.key, g] for g in ids] for b in blocks}
    every = [o for c in chosen.values() for o in c]
    return chosen, sum(o.loss for o in every), sum(o.cost for o in every) / sum(dense.values())
