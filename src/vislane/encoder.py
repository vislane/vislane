"""The same replacements in the vision encoder, where every token is a patch and goes through one lane."""

from __future__ import annotations

import torch.nn.functional as fn

from .blocks import Block
from .budget import Option
from .lanes import build, ffn_lane, low
from .solve import Solution


class EncoderLanes:
    """add(name, plan, solutions) builds a variant, select(name) activates it (None: the original encoder)."""

    def __init__(self, blocks: list[Block]):
        self.blocks, self.variants, self.active = {b.key: b for b in blocks if b.comp == "enc"}, {}, None
        for b in self.blocks.values():
            (self._patch_ffn if b.kind == "ffn" else self._patch_attention)(b)

    def select(self, name: str | None) -> None:
        self.active = name

    def add(self, name: str, plan: dict[str, list[Option]], sols: dict[str, Solution]) -> None:
        built = {k: build(self.blocks[k], sols[k], c) for k, c in plan.items()}
        self.variants[name] = {k: v for k, v in built.items() if v is not None}

    def _lane(self, b: Block) -> tuple[dict, dict] | None:
        c = self.variants[self.active].get(b.key) if self.active is not None else None
        return None if c is None else (c, c["lanes"][0])

    @staticmethod
    def _flat(f, x):
        return f(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)

    def _patch_ffn(self, b: Block) -> None:
        orig = b.module.forward
        b.module.forward = lambda x: orig(x) if (c := self._lane(b)) is None else self._flat(lambda t: ffn_lane(b, *c, t), x)

    def _patch_attention(self, b: Block) -> None:
        orig, held = b.module.forward, {}

        def project(n, lin):
            def forward(x):
                """The first projection computes the lane of all of them."""
                c = self._lane(b)
                if c is None or "in" not in c[1]:
                    return fn.linear(x, lin.weight, lin.bias)
                if n not in held:
                    held.update(zip(b.inputs, self._flat(lambda t: low(c[0]["in"], c[1]["in"], t), x).split(b.widths, -1)))
                return held.pop(n)
            return forward

        def output(lin):
            def forward(x):
                c = self._lane(b)
                return (fn.linear(x, lin.weight, lin.bias) if c is None or "out" not in c[1]
                        else self._flat(lambda t: low(c[0]["out"], c[1]["out"], t), x))
            return forward
        for n in b.inputs:
            b.linear(n).forward = project(n, b.linear(n))
        b.linear(b.output).forward = output(b.linear(b.output))

        def forward(*args, **kwargs):
            c = self._lane(b)
            held.clear()
            if c is None or c[1]["mode"] != "sur":
                return orig(*args, **kwargs)
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            y = self._flat(lambda t: low(c[0]["sur"], c[1]["sur"], t), x)
            return y if hasattr(b.module, "qkv") else (y, None)
        b.module.forward = forward
