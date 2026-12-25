"""Which visual tokens matter: a linear function fitted to the gradients of the calibration.

The gradient energy, and with it the loss of any replacement, sits on a small part
of the visual tokens. `fit` predicts it: the salience of a token is the ridge
regression of the logarithm of its share of the energy of its prompt. It is fitted
twice. Before the first layer only the token itself is known, x. At a later layer
(`second_layer`) the text has begun to look at the image, and the attention that
the token receives from the text in every head of that layer joins the regression:
the blocks after it follow a ranking that depends on the question.

`EncoderAttention` and `DecoderAttention` are the scores that token-pruning
methods rank by, for comparison.
"""

from __future__ import annotations

import torch
import torch.nn.functional as fn

from .blocks import rotary, rotate

Tensor = torch.Tensor
BINS = 100                                 # parts of the ranking whose energies the calibration keeps


def edges(n: int, fractions: tuple[float, ...]) -> list[int]:
    """Where each group ends in the ranking of n tokens."""
    return [round(sum(fractions[: g + 1]) * n) for g in range(len(fractions) - 1)] + [n]


def widths(mask: Tensor, values: Tensor | None, fractions: tuple[float, ...]) -> Tensor:
    """Group of every marked token, in order: 0 for the most salient fraction of its row, then 1, ..."""
    counts = mask.sum(1).tolist()
    out = torch.zeros(sum(counts), dtype=torch.long, device=mask.device)
    if len(fractions) == 1:
        return out
    assert values is not None and len(values) == len(out), (None if values is None else len(values), len(out))
    start = 0
    for n in counts:
        order, edge = values[start:start + n].argsort(descending=True, stable=True), 0
        for g, stop in enumerate(edges(n, fractions)):
            out[start + order[edge:stop]] = g
            edge = stop
        start += n
    return out


def second_layer(layers: int) -> int:
    """The layer whose attention gives the second ranking."""
    return round(0.375 * layers)


def later(layer: int, kind: str, second: int) -> bool:
    """Whether a block of the language model comes after the second ranking."""
    return layer > second or (layer == second and kind == "ffn")


def text_attention(q: Tensor, k: Tensor, allowed: Tensor, visual: Tensor) -> Tensor:
    """What the text looks at: (rows, visual tokens, 3 x heads), logarithms relative to the mean of the image.

    q: queries of the text tokens (rows, heads, text, size), the last one last; k: keys of all tokens; allowed:
    (rows, text, tokens), the causal mask; visual: (rows, visual tokens), their positions, all before the question.
    Per head: the attention from the last token, and the mean and the maximum over the text after the image.
    """
    a = (q.float() @ k.float().transpose(-1, -2) / q.shape[-1] ** 0.5).masked_fill(~allowed[:, None], float("-inf")).softmax(-1)
    a = a.gather(3, visual[:, None, None].expand(-1, a.shape[1], a.shape[2], -1))
    after = allowed.gather(2, visual[:, None, -1:].expand(-1, allowed.shape[1], -1)).sum(1)              # tokens that see the whole image
    f = torch.cat([a[:, :, -1], a.sum(2) / after[..., None], a.amax(2)], 1).clamp_min(1e-9).log().transpose(1, 2)
    return f - f.mean(1, keepdim=True)


# the fit

class Ridge:
    """Sums for the regression of a scalar on a vector of features; `a + b` pools two sets."""

    def __init__(self, d: int):
        self.n, self.y = 0, 0.0
        self.x, self.xy = (torch.zeros(d, dtype=torch.float64) for _ in range(2))
        self.xx = torch.zeros(d, d, dtype=torch.float64)

    def add(self, x: Tensor, y: Tensor) -> None:
        x, y = x.double(), y.double()
        self.n, self.y = self.n + len(x), self.y + float(y.sum())
        self.x += x.sum(0)
        self.xy += x.T @ y
        self.xx += x.T @ x

    def __add__(self, other: "Ridge") -> "Ridge":
        out = Ridge(len(self.x))
        for k in ("n", "y", "x", "xy", "xx"):
            setattr(out, k, getattr(self, k) + getattr(other, k))
        return out

    def weights(self, damp: float) -> Tensor:
        """Centred regression with a ridge of damp times the variance of every feature."""
        mean = self.x / self.n
        cov = self.xx / self.n - torch.outer(mean, mean)
        cov.diagonal().mul_(1 + damp).clamp_min_(1e-300)
        return torch.linalg.solve(cov, self.xy / self.n - mean * self.y / self.n)


def energies(rows: list[dict], used: Tensor | None = None) -> list[Tensor]:
    """The gradient energy of every token, summed over the blocks (those in `used`), each of which counts the same."""
    total = sum(r["e"].double().sum(1) for r in rows)
    scale = torch.where(total > 0, 1 / total.clamp_min(1e-300), 0.0)
    if used is not None:
        scale = scale * used
    return [scale @ r["e"].double() for r in rows]


def fit(rows: list[dict], features: tuple[str, ...] = ("x",), used: Tensor | None = None, damp: float = 0.1) -> tuple[Tensor, list[Tensor]]:
    """w, and for every prompt the scores of its tokens under a w fitted without that prompt's half of the set.

    rows: per prompt e, the energies of its visual tokens (blocks, tokens), and the features to regress on: x, the
    tokens as they enter the language model, and a, their `text_attention`. used: the blocks the ranking is for.
    """
    f = lambda r: torch.cat([r[k].double() for k in features], 1)
    d = f(rows[0]).shape[1]
    halves = Ridge(d), Ridge(d)
    for i, (r, e) in enumerate(zip(rows, energies(rows, used))):
        if e.sum() > 0:
            halves[i % 2].add(f(r), (e / e.sum()).clamp_min(1e-12).log())
    others = halves[1].weights(damp), halves[0].weights(damp)
    return (halves[0] + halves[1]).weights(damp), [f(r) @ others[i % 2] for i, r in enumerate(rows)]


def parts(rows: list[dict], scores: list[Tensor]) -> Tensor:
    """(blocks, BINS): the part of each block's energy in every hundredth of the ranking, most salient first."""
    out = torch.zeros(rows[0]["e"].shape[0], BINS, dtype=torch.float64)
    for r, s in zip(rows, scores):
        out.index_add_(1, widths(torch.ones(1, len(s), dtype=torch.bool), s, (1 / BINS,) * BINS), r["e"].double())
    return out / out.sum(1, keepdim=True).clamp_min(1e-300)


# the scores of token pruning

def received(q: Tensor, k: Tensor, limit: int = 2 ** 27) -> Tensor:
    """Mean attention received by every key, (rows, keys), from q, k of shape (rows, heads, tokens, size).

    limit: attention weights held at once.
    """
    out, chunk = 0.0, max(1, limit // (q.shape[0] * q.shape[1] * k.shape[2]))
    for s in range(0, q.shape[2], chunk):
        out = out + (q[:, :, s:s + chunk] @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1).sum((1, 2))
    return out / (q.shape[1] * q.shape[2])


class EncoderAttention:
    """The scores by which VisionZip ranks the patches, in the last encoder layer in use, averaged over the heads: the
    attention that each receives from the class token or, in an encoder without one, from all the patches.

    `values` holds the scores of the visual tokens of the last prompts, in order: each token has the score of its
    patches, their mean where the projector merges several.
    """

    def __init__(self, vlm):
        self.vlm, self.values = vlm, None
        layer = vlm.encoder_layers[-1]
        attn = getattr(layer, "self_attn", None) or layer.attn
        self.handle = attn.register_forward_pre_hook(self._fused if hasattr(attn, "qkv") else self._separate, with_kwargs=True)
        self.undo = vlm.follow_patches(self)

    def _separate(self, m, args, kwargs) -> None:
        """CLIP, SigLIP: (tiles, tokens, size), the class token first where there is one."""
        x = (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]).detach().float()
        f = lambda p: fn.linear(x, p.weight.float(), p.bias.float()).unflatten(-1, (m.num_heads, -1)).transpose(1, 2)
        n = self.vlm.class_tokens
        self.patches(received(f(m.q_proj)[:, :, : n or None], f(m.k_proj))[:, n:])

    def _fused(self, m, args, kwargs) -> None:
        """Qwen2-VL: all the images of the batch in one sequence, rotary positions."""
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb_vision
        x = (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]).detach().float()
        qkv = fn.linear(x, m.qkv.weight.float(), m.qkv.bias.float()).reshape(len(x), 3, m.num_heads, -1)
        q, k = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], *(p.float() for p in kwargs["position_embeddings"]))
        cut = kwargs["cu_seqlens"].tolist()
        self.patches(torch.cat([received(q[a:b].transpose(0, 1)[None], k[a:b].transpose(0, 1)[None])[0] for a, b in zip(cut, cut[1:])]))

    def patches(self, s: Tensor) -> None:
        self.raw = s
        self.values = self.vlm.token_scores(s)                       # None where `follow_patches` fills it later

    def remove(self) -> None:
        self.handle.remove()
        self.undo()


class DecoderAttention:
    """The attention of the text to the visual tokens in one layer of the language model.

    Set `mask` and `last`, the position of the last prompt token, before the forward pass of a single prompt.
    `features` holds the `text_attention`, `values` the attention of the last token averaged over the heads, by which
    FastV ranks the tokens in layer 2.
    """

    def __init__(self, vlm, layer: int = 2):
        self.values = self.features = self.mask = self.last = None
        self.handle = vlm.lm.layers[layer].self_attn.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, m, args, kwargs) -> None:
        if self.mask is None:
            return
        n, visual = self.last + 1, self.mask[0].nonzero().flatten()
        x = (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]).detach()[:, :n]
        cos, sin = (u[:, :n].float() for u in rotary(m, kwargs["position_embeddings"]))
        f = lambda p, t: fn.linear(t, p.weight, p.bias).float().unflatten(-1, (-1, m.head_dim)).transpose(1, 2)
        first = int(visual[-1]) + 1
        q, k = rotate(f(m.q_proj, x[:, first:]), cos[:, first:], sin[:, first:]), rotate(f(m.k_proj, x), cos, sin)
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        allowed = torch.arange(n, device=x.device)[None] <= torch.arange(first, n, device=x.device)[:, None]
        self.features = text_attention(q, k, allowed[None], visual[None])[0]
        self.values, self.mask = (q[:, :, -1:] @ k.transpose(-1, -2) / m.head_dim ** 0.5).softmax(-1).mean(1)[0, 0, visual], None

    def remove(self) -> None:
        self.handle.remove()
