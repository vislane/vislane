"""The blocks a lane can replace.

A *block* is the attention or the feed-forward update of one layer: it reads the
normalized hidden state x and adds its output y to the residual stream. Row
convention throughout: x and y have shape (tokens, d) and a projection is x W + b.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

Tensor = torch.Tensor


@dataclass
class Block:
    comp: str                          # "lm": language model, "enc": vision encoder
    layer: int
    kind: str                          # "attn" or "ffn"
    module: nn.Module
    inputs: tuple[str, ...]            # projections that read x; queries first in an attention block
    output: str                        # projection that writes y

    @property
    def key(self) -> str:
        return f"{self.comp}.{self.layer}.{self.kind}"

    @property
    def reads_text(self) -> bool:
        """Whether text tokens attend to the keys and values of this block's visual tokens."""
        return self.comp == "lm" and self.kind == "attn"

    def linear(self, name: str) -> nn.Linear:
        return getattr(self.module, name)

    @property
    def d(self) -> int:
        return self.linear(self.inputs[0]).in_features

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(self.linear(n).out_features for n in self.inputs)

    @property
    def hidden(self) -> int:
        """Width of what the output projection reads."""
        return self.linear(self.output).in_features

    def gram(self, names: tuple[str, ...] | None = None) -> Tensor:
        """sum W W' over the given input projections (all by default), (d, d)."""
        ws = [self.linear(n).weight.double() for n in names or self.inputs]
        return sum(w.T @ w for w in ws)


def rotary(m: nn.Module, embeddings: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    """The cosines and sines of a decoder layer, (rows, tokens, head size); Qwen2-VL has one section of the head per axis."""
    if not (getattr(m, "rope_scaling", None) and "mrope_section" in m.rope_scaling):
        return embeddings
    sections = m.rope_scaling["mrope_section"] * 2
    return tuple(torch.cat([s[i % 3] for i, s in enumerate(u.split(sections, -1))], -1) for u in embeddings)


def rotate(h: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary positions applied to queries or keys, (rows, heads, tokens, head size)."""
    a, b = h.chunk(2, -1)
    return h * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]


def last_logits(model, inputs: dict, n: int, **kw):
    """The logits of the last n positions, (rows, n, vocabulary), and the model's output."""
    out = model.model(**inputs, **{"use_cache": False} | kw)
    return model.lm_head(out.last_hidden_state[:, -n:]), out


def blocks_of(vlm, comps=("lm",)) -> list[Block]:
    """The attention and feed-forward blocks of the named components, in order."""
    out = []
    if "enc" in comps:
        for i, layer in enumerate(vlm.encoder_layers):
            attn = getattr(layer, "self_attn", None) or layer.attn
            fused = hasattr(attn, "qkv")                             # Qwen2-VL's encoder
            out.append(Block("enc", i, "attn", attn, ("qkv",) if fused else ("q_proj", "k_proj", "v_proj"),
                             "proj" if fused else "out_proj"))
            out.append(Block("enc", i, "ffn", layer.mlp, ("fc1",), "fc2"))
    if "lm" in comps:
        for i, layer in enumerate(vlm.lm.layers):
            out.append(Block("lm", i, "attn", layer.self_attn, ("q_proj", "k_proj", "v_proj"), "o_proj"))
            out.append(Block("lm", i, "ffn", layer.mlp, ("gate_proj", "up_proj"), "down_proj"))
    return out
