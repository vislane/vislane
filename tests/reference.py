"""The lanes written the plain way: every projection runs on every token, and the rows of each lane are replaced."""

import torch
import torch.nn.functional as fn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

from vislane.salience import EncoderAttention


def lane(pair, bias, x):
    (a, b), (c, r) = pair, bias
    return c + (x @ a[:, :r]) @ b[:r]


class PlainLanes:
    def __init__(self, vlm, blocks):
        self.blocks, self.variants, self.active, self.mask, self.attention = blocks, {}, None, None, EncoderAttention(vlm)
        self.entry, self.held = vlm.lm.register_forward_pre_hook(self._enter, with_kwargs=True), {}
        for b in blocks:
            for n in (*b.inputs, b.output):
                self._linear(b, n, b.linear(n))
            self._block(b)

    def _enter(self, _, args, kwargs):
        if kwargs["inputs_embeds"].shape[1] > 1:
            self.x = kwargs["inputs_embeds"]

    def select(self, name):
        self.active = name

    def remove(self):
        self.entry.remove()
        self.attention.remove()

    def _lanes(self, b, x):
        """The block's factors and, for each of its lanes, a mask of the tokens in it."""
        v = self.variants[self.active] if self.active else None
        c = v["blocks"].get(b.key) if v else None
        if c is None or self.mask is None or tuple(self.mask.shape) != tuple(x.shape[:2]):
            return None, []
        s = v["salience"]
        again = isinstance(s, dict) and "layer" in s and (b.layer > s["layer"] or (b.layer == s["layer"] and b.kind == "ffn"))
        group, start = torch.full(self.mask.shape, -1), 0
        for row, marked in enumerate(self.mask):
            where = marked.nonzero().flatten().tolist()
            if isinstance(s, str):
                score = self.attention.values[start:start + len(where)].tolist()
            elif again:
                score = [float((self.x[row, i] * s["w_x"]).sum() + (f * s["w_a"]).sum()) for i, f in zip(where, self._look(row, where))]
            else:
                score = [float((self.x[row, i] * s["w"]).sum()) for i in where]
            start += len(where)
            for i, own in enumerate(score):
                ahead = sum(t > own or (t == own and j < i) for j, t in enumerate(score))
                cuts = [round(sum(v["fractions"][:g + 1]) * len(where)) for g in range(len(v["fractions"]))]
                group[row, where[i]] = next(g for g, cut in enumerate(cuts) if ahead < cut)
        return c, [(l, sum(group == g for g in l["groups"]).bool()) for l in c["lanes"]]

    def _look(self, row, where):
        """The attention of the text to the visual tokens `where` of a row, in the layer of the second ranking."""
        m, q, k, at = self.held["module"], *(self.held[n][row] for n in ("q_proj", "k_proj")), self.held["at"]
        q, k = (t.view(len(t), -1, m.head_dim).transpose(0, 1)[None] for t in (q, k))
        if getattr(m, "rope_scaling", None) and "mrope_section" in m.rope_scaling:
            q, k = apply_multimodal_rotary_pos_emb(q, k, *(u[:, row:row + 1] for u in at), m.rope_scaling["mrope_section"])
        else:
            q, k = apply_rotary_pos_emb(q, k, *(u[row:row + 1] if len(u) > 1 else u for u in at))
        q, k, out = q[0], k[0], []
        for h in range(len(q)):
            rows = []
            for t in range(max(where) + 1, q.shape[1]):              # the text after the image
                score = q[h, t] @ k[h * len(k) // len(q), :t + 1].T / m.head_dim ** 0.5
                rows.append(score.softmax(-1)[where])
            rows = torch.stack(rows)
            out.append(torch.stack([rows[-1], rows.mean(0), rows.amax(0)]))
        out = torch.stack(out, 1).flatten(0, 1).log().T              # (visual tokens, last of every head, means, maxima)
        return out - out.mean(0)

    def _linear(self, b, name, lin):
        def forward(x):
            y = fn.linear(x, lin.weight, lin.bias).clone()
            c, lanes = self._lanes(b, x)
            for l, on in lanes:
                for kind, names in (("in", b.inputs), ("kv", b.inputs[1:])):
                    if kind in l and name in names:
                        widths = [b.linear(n).out_features for n in names]
                        y[on] = lane(c[kind], l[kind], x).split(widths, -1)[names.index(name)][on]
                if "out" in l and name == b.output:
                    y[on] = lane(c["out"], l["out"], x)[on]
            s = self.variants[self.active]["salience"] if self.active else None
            if isinstance(s, dict) and s.get("layer") == b.layer and b.kind == "attn" and self.mask is not None and x.shape[:2] == self.mask.shape:
                self.held[name] = y
            return y
        lin.forward = forward

    def _block(self, b):
        orig = b.module.forward

        def forward(*args, **kwargs):
            s = self.variants[self.active]["salience"] if self.active else None
            if isinstance(s, dict) and s.get("layer") == b.layer and b.kind == "attn":
                self.held |= {"module": b.module, "at": kwargs["position_embeddings"]}
            out = orig(*args, **kwargs)
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            y = (out[0] if isinstance(out, tuple) else out).clone()
            c, lanes = self._lanes(b, x)
            for l, on in lanes:
                if l["mode"] == "sur":
                    y[on] = lane(c["sur"], l["sur"], x)[on]
            return (y, *out[1:]) if isinstance(out, tuple) else y
        b.module.forward = forward
