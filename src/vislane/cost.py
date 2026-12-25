"""Multiply-accumulate counts of a prompt, for the original model and for lanes.

The convention is that of the visual-computation papers (ShortV, FastV): the
projections count for every token, and attention costs 2 T_q T d for T_q queries
over T tokens, without the causal half. Norms, embeddings and the single logit
vector are left out. One MAC is two FLOPs.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace


@dataclass
class LM:
    layers: int
    e: int                       # hidden size
    q: int                       # width of the queries (heads x head size), also the output projection's input
    kv: int                      # width of the keys, and of the values
    f: int                       # hidden width of the gated feed-forward block

    def blocks(self) -> list[SimpleNamespace]:
        """The shapes of the blocks, for vislane.budget, without the weights."""
        shape = {"attn": dict(widths=(self.q, self.kv, self.kv), hidden=self.q), "ffn": dict(widths=(self.f, self.f), hidden=self.f)}
        return [SimpleNamespace(comp="lm", layer=l, kind=k, key=f"lm.{l}.{k}", d=self.e, reads_text=k == "attn", **shape[k])
                for l in range(self.layers) for k in ("attn", "ffn")]

    def dense_layer(self, queries: int, total: int) -> float:
        """One layer for `queries` of the `total` tokens."""
        return queries * (self.e * (self.q + 2 * self.kv) + self.q * self.e + 3 * self.e * self.f) + 2 * queries * total * self.q

    def block(self, kind: str, conf: dict, queries: int, total: int) -> float:
        """An attention or feed-forward block on the visual tokens, as configured in a plan."""
        e, mode = self.e, conf["mode"]
        wide = self.q + 2 * self.kv if kind == "attn" else 2 * self.f
        f = self.q if kind == "attn" else self.f
        attend = 2 * total * self.q if kind == "attn" else 0
        if mode == "dense":
            return queries * (e * wide + f * e + attend)
        if mode == "fact":
            ri, ro = conf["r_in"], conf["r_out"]
            return queries * ((e * wide if ri is None else ri * (e + wide)) + (f * e if ro is None else ro * (f + e)) + attend)
        rk = conf["r_kv"]                                            # surrogate: the text still reads keys and values
        kv = 0 if kind == "ffn" else e * 2 * self.kv if rk is None else rk * (e + 2 * self.kv)
        return queries * (kv + 2 * conf["r"] * e)

    def prompt(self, visual: float, text: float, plan: dict | None = None, fractions: tuple[float, ...] = (1.0,)) -> dict:
        """MACs of the prefill: the image tokens' part, the text tokens' part, and their sum.

        plan: for every block one configuration per group of visual tokens; fractions: the sizes of the groups.
        """
        t = visual + text
        txt = self.layers * self.dense_layer(text, t)
        vis = self.layers * self.dense_layer(visual, t)
        if plan is not None:
            vis = sum(self.block(k, c, f * visual, t) for l in range(self.layers) for k in ("attn", "ffn")
                      for f, c in zip(fractions, plan[f"lm.{l}.{k}"], strict=True))
        return {"visual": vis, "text": txt, "total": vis + txt}


@dataclass
class Encoder:
    layers: int                  # layers whose output is used
    e: int
    f: int
    window: int = 0              # tokens attending to each other; 0: the whole sequence

    def image(self, patches: int) -> float:
        w = self.window or patches
        return self.layers * (patches * (4 * self.e ** 2 + 2 * self.e * self.f) + 2 * patches * w * self.e)


# language model, vision encoder, projector (MACs per image token of the language model)
MODELS = {
    "smolvlm": (LM(24, 2048, 2048, 2048, 8192), Encoder(27, 1152, 4304, 729), 9 * 1152 * 2048),
    "llava15_7b": (LM(32, 4096, 4096, 4096, 11008), Encoder(23, 1024, 4096, 577), 1024 * 4096 + 4096 ** 2),
    "llavanext_7b": (LM(32, 4096, 4096, 4096, 11008), Encoder(23, 1024, 4096, 577), 1024 * 4096 + 4096 ** 2),
    "llavanext_13b": (LM(40, 5120, 5120, 5120, 13824), Encoder(23, 1024, 4096, 577), 1024 * 5120 + 5120 ** 2),
    "qwen2vl_7b": (LM(28, 3584, 3584, 512, 18944), Encoder(32, 1280, 5120), (4 * 1280) ** 2 + 4 * 1280 * 3584),
}


def qkv_only(model: str, rho: float, visual: int, text: int) -> float:
    """MACs of the prefill when the Q/K/V projections of every token keep a share rho (LSVD, QSVD, WSVD)."""
    lm = MODELS[model][0]
    t = visual + text
    return lm.prompt(visual, text)["total"] - (1 - rho) * lm.layers * t * lm.e * (lm.q + 2 * lm.kv)
