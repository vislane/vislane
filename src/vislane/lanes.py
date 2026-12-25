"""The lanes in the running model.

`Lanes` patches the language model's blocks so that the visual tokens follow the
selected variant while the text tokens go through the original weights. The work
saved is really saved: every block sorts the tokens by lane, so that a lane is a
slice, computes each slice with its own factors, and puts the tokens back in
place; where a surrogate replaces an attention update the tokens concerned issue
no queries. Neighbouring lanes share a matrix product where launching another one
would take longer; the result is the same. A prompt without visual tokens, every
token before the first one, and every decoding step run the original model.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as fn

from .blocks import Block, Tensor, rotary, rotate
from .budget import Option
from .salience import EncoderAttention, edges, later, text_attention, widths
from .solve import Solution


def balance(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """The same product with every channel's scale shared evenly by its column of a and its row of b.

    The solver's factors carry the scale of the gradients on one side and its
    inverse on the other, which half precision cannot hold. Channel by channel,
    so that the factors stay nested.
    """
    tiny = torch.finfo(a.dtype).tiny
    c = (b.abs().amax(1).clamp_min(tiny) / a.abs().amax(0).clamp_min(tiny)).sqrt()
    return a * c, b / c[:, None]


def low(pair: tuple[Tensor, Tensor], bias: tuple[Tensor, int], x: Tensor) -> Tensor:
    """bias + (x A_r) B_r at the rank r that the bias belongs to."""
    a, b, r = *pair, bias[1]
    return bias[0].expand(len(x), -1) if r == 0 else torch.addmm(bias[0], x @ a[:, :r], b[:r])


def linear(w: Tensor, bias: Tensor | None, x: Tensor, out: Tensor) -> None:
    """x W' + bias, written into `out`."""
    if bias is None:
        torch.mm(x, w.T, out=out)
    else:
        torch.addmm(bias, x, w.T, out=out)


def fuse(b: Block) -> tuple[Tensor, Tensor | None]:
    """The input projections of a block as one matrix, of which their weights become views, and their biases."""
    ls = [b.linear(n) for n in b.inputs]
    w = torch.cat([l.weight.data for l in ls])
    for l, part in zip(ls, w.split(b.widths)):
        l.weight.data = part
    return w, None if ls[0].bias is None else torch.cat([l.bias.data for l in ls])


def build(b: Block, s: Solution, chosen: list[Option]) -> dict | None:
    """The lanes of one block, or None if every group keeps the original weights.

    {"lanes": [...], "in": (A, B), "kv": (A, B), "out": (A, B), "sur": (A, B)}: the factors are stored once, at the
    largest rank in use. A lane is {"groups": (0, 1), "mode": "dense" | "fact" | "sur", "in": (bias, rank), ...} with
    a bias and a rank for every kind of factors it uses.
    """
    confs: dict[tuple, dict] = {}
    for g, o in enumerate(chosen):
        confs.setdefault(tuple(sorted(o.conf.items(), key=str)), o.conf | {"groups": ()})["groups"] += (g,)
    lanes = list(confs.values())
    if all(c["mode"] == "dense" for c in lanes):
        return None
    ref, linears = b.linear(b.output).weight, [b.linear(n) for n in b.inputs]
    out = {"lanes": [{"groups": c["groups"], "mode": c["mode"]} for c in lanes]}
    for kind, name, of in (("in", "r_in", linears), ("kv", "r_kv", linears[1:]), ("out", "r_out", [b.linear(b.output)]), ("sur", "r", [])):
        ranks = [c.get(name) for c in lanes]
        if all(r is None for r in ranks):
            continue
        f = s.factors(kind, max(r for r in ranks if r is not None), of)
        for lane, r in zip(out["lanes"], ranks):
            if r is not None:
                lane[kind] = (f.bias(r).to(ref.device, ref.dtype), r)
        out[kind] = tuple(t.to(ref.device, ref.dtype) for t in balance(f.a, f.b))
        if not all(bool(torch.isfinite(t).all()) for t in (*out[kind], *(l[kind][0] for l in out["lanes"] if kind in l))):
            raise FloatingPointError(f"{b.key}: a factor does not fit {ref.dtype}")
    return out


class Order(NamedTuple):
    """The tokens of the current prompts sorted by lane, the text first; within a lane row by row, in order."""
    index: Tensor                          # of the sorted tokens, into (rows x tokens)
    back: Tensor                           # the inverse
    ends: tuple[int, ...]                  # where the text ends, and each group
    group: Tensor                          # of the sorted visual tokens: the place of their group in the list


class Asking(NamedTuple):
    """The first tokens of an order, those that issue queries."""
    rowwise: Tensor                        # sorts them by row and position again
    lanewise: Tensor                       # the inverse
    at: Tensor                             # (rows, n): their positions in the prompts


class Router:
    """Where the text and each group of visual tokens are in the current prompts: `label` is the group, -1 for text."""

    def __init__(self, mask: Tensor, group: Tensor, fractions: tuple[float, ...]):
        n = mask.sum(1).tolist()
        assert len(set(n)) == 1, "the rows of a batch need the same number of visual tokens"
        self.rows, self.size = mask.shape
        self.label = torch.full(mask.shape, -1, device=mask.device)
        self.label[mask] = group
        ends = edges(n[0], fractions)
        self.text, self.sizes, self.kept = self.size - n[0], [b - a for a, b in zip([0, *ends], ends)], {}

    def once(self, key, f):
        if key not in self.kept:
            self.kept[key] = f()
        return self.kept[key]

    def order(self, groups: tuple[int, ...]) -> Order:
        """The text, then the groups as listed."""
        def f():
            place = torch.tensor([0, *(1 + groups.index(g) for g in range(len(groups)))], device=self.label.device)     # text, group 0, ...
            index, ends = place[self.label.flatten() + 1].argsort(stable=True), [self.text * self.rows]
            for g in groups:
                ends.append(ends[-1] + self.sizes[g] * self.rows)
            count = torch.tensor([self.sizes[g] * self.rows for g in groups], device=index.device)
            return Order(index, inverse(index), tuple(ends), torch.arange(len(groups), device=index.device).repeat_interleave(count, output_size=ends[-1] - ends[0]))
        return self.once(groups, f)

    def asking(self, groups: tuple[int, ...], k: int) -> Asking:
        """The text and the first k of the groups."""
        def f():
            o = self.order(groups)
            index = o.index[: o.ends[k]]
            rowwise = index.argsort()
            return Asking(rowwise, inverse(rowwise), (index[rowwise] % self.size).view(self.rows, -1))
        return self.once((groups, k), f)

    def causal(self, groups: tuple[int, ...], k: int, seen: int, total: int) -> Tensor:
        """(rows, 1, n, total): what the asking tokens attend to."""
        at = self.asking(groups, k).at
        return self.once((groups, k, seen, total), lambda: torch.arange(total, device=at.device) <= (at + seen)[:, None, :, None])


def inverse(index: Tensor) -> Tensor:
    return torch.empty_like(index).index_copy_(0, index, torch.arange(len(index), device=index.device))


class Running(NamedTuple):
    """A block's lanes as they run."""
    lanes: list[dict]                      # those that issue queries first
    groups: tuple[int, ...]                # the groups of tokens in that order
    asks: int                              # how many of the groups issue queries
    bias: dict[str, Tensor]                # for every kind of factors one row per group: its constant


def ready(c: dict) -> Running:
    lanes = sorted(c["lanes"], key=lambda l: l["mode"] == "sur")
    bias = {}
    for kind in ("in", "kv", "out", "sur"):
        if kind in c:
            some = next(l[kind][0] for l in lanes if kind in l)
            bias[kind] = torch.stack([l[kind][0] if kind in l else torch.zeros_like(some) for l in lanes for _ in l["groups"]])
    return Running(lanes, tuple(g for l in lanes for g in l["groups"]), sum(len(l["groups"]) for l in lanes if l["mode"] != "sur"), bias)


def spans(lanes: list[dict], ends: tuple[int, ...]) -> list[tuple[dict, slice]]:
    out, g = [], 0
    for l in lanes:
        start, g = ends[g], g + len(l["groups"])
        out.append((l, slice(start, ends[g])))
    return out


def without(lanes: list[dict], ends: tuple[int, ...], *kinds: str) -> list[slice]:
    """The text and the lanes without factors of these kinds, neighbours in one slice."""
    out = [slice(0, ends[0])]
    for l, s in spans(lanes, ends):
        if not any(k in l for k in kinds):
            if out[-1].stop == s.start:
                out[-1] = slice(out[-1].start, s.stop)
            else:
                out.append(s)
    return out


def through(c: dict, kind: str, block: Running, o: Order, x: Tensor, out: Tensor, launch: float) -> None:
    """bias + (x A_r) B_r, written into `out`, for the lanes with factors of this kind, each at its own rank r.

    Neighbours go through one product at the larger rank, with the directions beyond a lane's own rank set to zero, if
    the additional work is less than `launch` MACs.
    """
    if kind not in c:
        return
    (a, b), bundles = c[kind], []
    for l, s in spans(block.lanes, o.ends):
        if kind not in l:
            continue
        r = l[kind][1]
        if bundles and bundles[-1][0].stop == s.start:
            t, top, parts = bundles[-1]
            more = (t.stop - t.start) * max(r - top, 0) + (s.stop - s.start) * max(top - r, 0)
            if more * (a.shape[0] + b.shape[1]) < launch:
                bundles[-1] = slice(t.start, s.stop), max(r, top), [*parts, (s, r)]
                continue
        bundles.append((s, r, [(s, r)]))
    for s, top, parts in bundles:
        if s.start == s.stop:
            continue
        bias = block.bias[kind]
        g = o.group[s.start - o.ends[0]: s.stop - o.ends[0]]
        bias = bias.index_select(0, g) if len(parts) > 1 else bias[next(i for i, e in enumerate(o.ends) if e == s.stop) - 1]
        if top == 0:
            out[s] = bias
            continue
        t = x[s] @ a[:, :top]
        for p, r in parts:
            if r < top:
                t[p.start - s.start: p.stop - s.start, r:] = 0
        torch.addmm(bias, t, b[:top], out=out[s])


class Lanes:
    """add(name, plan, solutions, fractions, salience) builds a variant, select(name) activates it (None: the
    original model), and `mask` marks the visual tokens of the prompts about to run, (rows, tokens).

    A variant is {"fractions": (...), "salience": s, "blocks": {block key: build(...)}}. s = {"w"} ranks the tokens by
    x w as they enter the language model; with {"w", "layer", "w_x", "w_a"} they are ranked again in the attention of
    that layer, by x w_x + a w_a with a their `text_attention`. s = "attention" ranks them as VisionZip does, by the
    attention they receive in the vision encoder, which then has to run after `mask` is set.
    """

    def __init__(self, vlm, blocks: list[Block]):
        self.blocks = {b.key: b for b in blocks if b.comp == "lm"}
        self.variants: dict[str, dict] = {}
        self.active: str | None = None
        self._mask, self._entry, self._again, self._routers, self._vlm, self._received = None, None, None, {}, vlm, None
        self._ready, self._fused = {}, {}
        weight = vlm.lm.layers[0].input_layernorm.weight
        self.launch = 3e9 if weight.is_cuda else 2e7                 # MACs done in the time that launching two products takes
        self._handle = vlm.lm.register_forward_pre_hook(self._enter, with_kwargs=True)
        for b in self.blocks.values():
            self._patch(b)

    @property
    def mask(self) -> Tensor | None:
        return self._mask

    @mask.setter
    def mask(self, m: Tensor | None) -> None:
        self._mask, self._entry, self._routers = m if m is not None and bool(m.any()) else None, None, {}

    def _enter(self, _, args, kwargs) -> None:
        x = kwargs.get("inputs_embeds")
        if self._mask is not None and x is not None and x.shape[:2] == self._mask.shape:
            self._entry, self._routers = x, {}

    def select(self, name: str | None) -> None:
        self.active = name

    def add(self, name: str, plan: dict[str, list[Option]], sols: dict[str, Solution], fractions: tuple[float, ...] = (1.0,),
            salience: dict | str | None = None) -> None:
        built = {k: build(self.blocks[k], sols[k], c) for k, c in plan.items()}
        self._install(name, fractions, salience, {k: v for k, v in built.items() if v is not None})

    def _install(self, name, fractions, salience, blocks) -> None:
        assert salience is not None or len(fractions) == 1
        salience = salience if len(fractions) > 1 else None          # one group: nothing to rank
        if isinstance(salience, str) and self._received is None:
            self._received = EncoderAttention(self._vlm)
        if isinstance(salience, dict):
            device = self._vlm.lm.layers[0].input_layernorm.weight.device
            salience = {k: v.float().to(device) if torch.is_tensor(v) else v for k, v in salience.items()}
        self.variants[name] = {"fractions": tuple(fractions), "salience": salience, "blocks": blocks}
        self._ready = {k: v for k, v in self._ready.items() if k[0] != name}

    def load(self, name: str, variant: dict) -> None:
        """A variant saved from `variants[name]`, moved to the model's device and type."""
        def to(v, ref):
            if torch.is_tensor(v):
                return v.to(ref.device, ref.dtype)
            if isinstance(v, dict):
                return {k: to(x, ref) for k, x in v.items()}
            return type(v)(to(x, ref) for x in v) if isinstance(v, (tuple, list)) else v
        self._install(name, variant["fractions"], variant["salience"],
                      {k: to(f, self.blocks[k].linear(self.blocks[k].output).weight) for k, f in variant["blocks"].items()})

    def remove(self) -> None:
        """Gives the blocks their own forward back."""
        for b in self.blocks.values():
            b.module.__dict__.pop("forward", None)
        self._handle.remove()
        if self._received is not None:
            self._received.remove()

    def _patch(self, b: Block) -> None:
        orig, run = b.module.forward, self._ffn if b.kind == "ffn" else self._attention

        def forward(*args, **kwargs):
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            v = self.variants[self.active] if self.active is not None else None
            if v is None or self._mask is None or tuple(self._mask.shape) != tuple(x.shape[:2]):
                return orig(*args, **kwargs)
            c, s, n = v["blocks"].get(b.key), v["salience"], len(v["fractions"])
            second = s.get("layer") if isinstance(s, dict) else None
            if second == b.layer and b.kind == "attn" and c is None:
                c = {"lanes": [{"groups": tuple(range(n)), "mode": "dense"}]}         # it has to give the second ranking
            if c is None:
                return orig(*args, **kwargs)
            key = self.active, second is not None and later(b.layer, b.kind, second)
            if key not in self._routers:
                self._routers[key] = Router(self._mask, widths(self._mask, self._scores(s, key[1]), v["fractions"]), v["fractions"])
            if (at := (self.active, b.key)) not in self._ready:
                self._ready[at] = ready(c)
            if b.key not in self._fused:
                self._fused[b.key] = fuse(b)
            return run(b, c, self._ready[at], self._routers[key], x, kwargs)
        b.module.forward = forward

    def _scores(self, salience: dict | str | None, again: bool) -> Tensor | None:
        """One score per visual token of the current prompts."""
        if isinstance(salience, dict):
            return self._again if again else self._entry[self._mask].float() @ salience["w"]
        return None if salience is None else self._received.values

    def _look(self, r: Router, at: Tensor, q: Tensor, k: Tensor, seen: int) -> None:
        """The second ranking, from the queries of the text (among those of the positions `at`) and the keys of a layer."""
        rows, s = torch.arange(r.rows, device=q.device)[:, None], self.variants[self.active]["salience"]
        text = (r.label.gather(1, at) < 0).nonzero()[:, 1].view(r.rows, -1)
        visual = (r.label >= 0).nonzero()[:, 1].view(r.rows, -1)
        allowed = torch.arange(r.size, device=q.device) <= at[rows, text][..., None]
        a = text_attention(q.transpose(1, 2)[rows, text].transpose(1, 2), k[:, :, seen:], allowed, visual)
        self._again = self._entry[self._mask].float() @ s["w_x"] + a.flatten(0, 1) @ s["w_a"]

    def _ffn(self, b: Block, c: dict, l: Running, r: Router, x: Tensor, kwargs: dict) -> Tensor:
        m, (w, bias), first, o = b.module, self._fused[b.key], b.widths[0], r.order(l.groups)
        work = [t for t in l.lanes if t["mode"] != "sur"]
        flat = x.reshape(-1, x.shape[-1]).index_select(0, o.index)
        h = flat.new_empty(o.ends[l.asks], sum(b.widths))            # the surrogates, at the end, need none
        for s in without(work, o.ends, "in"):
            linear(w, bias, flat[s], h[s])
        through(c, "in", l, o, flat, h, self.launch)
        h = activation(m)(h) if len(b.widths) == 1 else activation(m)(h[:, :first]) * h[:, first:]            # fc1, or gate and up
        return self._output(b, c, l, o, flat, h).view_as(x)

    def _output(self, b: Block, c: dict, l: Running, o: Order, x: Tensor, h: Tensor) -> Tensor:
        """The updates of all tokens in the order of the prompts, from the sorted inputs of the block and of its output projection."""
        lin, out = b.linear(b.output), torch.empty_like(x)
        for s in without([t for t in l.lanes if t["mode"] != "sur"], o.ends, "out"):
            linear(lin.weight, lin.bias, h[s], out[s])
        through(c, "out", l, o, h, out, self.launch)
        through(c, "sur", l, o, x, out, self.launch)
        return out.index_select(0, o.back)

    def _attention(self, b: Block, c: dict, l: Running, r: Router, x: Tensor, kwargs: dict):
        """The attention blocks of Llama and Qwen2-VL."""
        m, (w, bias), past, size = b.module, self._fused[b.key], kwargs.get("past_key_value"), b.module.head_dim
        o, a, every = r.order(l.groups), r.asking(l.groups, l.asks), l.asks == len(l.groups)
        end, wide = o.ends[l.asks], b.widths[0]
        flat = x.reshape(-1, x.shape[-1]).index_select(0, o.index)

        # queries, keys and values: original weights where a lane has no factors for them; a surrogate needs no queries
        h = flat.new_empty(len(flat), sum(b.widths))
        for s in without(l.lanes, o.ends, "in", "kv"):
            if s.start < end:
                linear(w, bias, flat[s.start:min(s.stop, end)], h[s.start:min(s.stop, end)])
            if s.stop > end:
                linear(w[wide:], None if bias is None else bias[wide:], flat[max(s.start, end):s.stop], h[max(s.start, end):s.stop, wide:])
        through(c, "in", l, o, flat, h, self.launch)
        through(c, "kv", l, o, flat, h[:, wide:], self.launch)

        # rotary positions, the same for the queries and the keys of a token; then everything in the order of the prompts
        cos, sin = r.once("rotary", lambda: rotary(m, kwargs["position_embeddings"]))
        at = r.once(("rotary", l.groups), lambda: [u.expand(r.rows, -1, -1).reshape(-1, size).index_select(0, o.index) for u in (cos, sin)])
        heads = wide // size
        t = rotate(h[:, : wide + b.widths[1]].view(len(h), -1, size), *at)
        q, k, v = t[:end, :heads].index_select(0, a.rowwise), t[:, heads:].index_select(0, o.back), h[:, wide + b.widths[1]:].index_select(0, o.back)
        q, k, v = (u.view(r.rows, -1, u[0].numel() // size, size).transpose(1, 2) for u in (q, k, v))
        seen = 0
        if past is not None:
            seen = past.get_seq_length(m.layer_idx)
            k, v = past.update(k, v, m.layer_idx, {"sin": sin, "cos": cos, "cache_position": kwargs.get("cache_position")})
        if (n := q.shape[1] // k.shape[1]) > 1:
            k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
        s = self.variants[self.active]["salience"]
        if isinstance(s, dict) and s.get("layer") == b.layer:
            self._look(r, a.at, q, k, seen)

        mask = kwargs.get("attention_mask")
        plain = mask is None and every and seen == 0
        if mask is not None:
            mask = mask[..., : k.shape[2]]
            mask = mask if every else mask.expand(r.rows, -1, -1, -1).gather(
                2, a.at[:, None, :, None].expand(-1, mask.shape[1], -1, mask.shape[-1]))
        elif not plain:
            mask = r.causal(l.groups, l.asks, seen, k.shape[2])
        y = fn.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=plain)
        y = y.transpose(1, 2).reshape(-1, b.hidden).index_select(0, a.lanewise)
        out = self._output(b, c, l, o, flat, y).view_as(x)
        return (out, None, past) if cos is not kwargs["position_embeddings"][0] else (out, None)     # Qwen2-VL returns three


def activation(m: torch.nn.Module):
    return getattr(m, "act_fn", None) or getattr(m, "activation_fn", None) or m.act


def ffn_lane(b: Block, c: dict, l: dict, x: Tensor) -> Tensor:
    """A feed-forward block through one lane."""
    if l["mode"] == "sur":
        return low(c["sur"], l["sur"], x)
    lin = lambda n, t: fn.linear(t, b.linear(n).weight, b.linear(n).bias)
    parts = low(c["in"], l["in"], x).split(b.widths, -1) if "in" in l else [lin(n, x) for n in b.inputs]
    act = activation(b.module)
    h = act(parts[0]) if len(parts) == 1 else act(parts[0]) * parts[1]            # fc1, or gate and up
    return low(c["out"], l["out"], h) if "out" in l else lin(b.output, h)
