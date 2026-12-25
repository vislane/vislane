"""The calibration pass: second moments of every block over the visual tokens."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as fn

from .blocks import Block, Tensor, last_logits


class Probe:
    """Hooks that see, for every block, the visual tokens' x, y and the gradients at them.

    `step` runs one calibration sample forward and backward and calls

        on_x(block, x), on_y(block, y)      the block's input and output
        on_g(block, g)                      the gradient at y
        on_h(block, h, hq)                  the gradient at x *through this block only*, and the part of
                                            it that comes through the queries (attention blocks)

    with one row per visual token. h needs no knowledge of the projections: it is
    sum_k g_k W_k' over the projections that read x.

    temper: the gradients of a draw are divided by E^(temper / 2), with E their squared norm (its geometric mean
    over the blocks, so that the scale of a block does not matter). The divergence of a few uncertain answers
    otherwise outweighs all the others; at 1/2 the sums follow the size of the logits' changes instead of its square.

    scale: multiplies the signal during the backward pass and is divided out of the gradients: float16 has no room for
    small ones. Where it makes a gradient overflow, the pass is repeated with a smaller signal.
    """

    def __init__(self, blocks: list[Block], temper: float = 0.0, scale: float = 1.0):
        self.blocks, self.mask, self.samples, self.draws, self.handles, self.up = blocks, None, 0, 0, [], scale
        self.live, self.temper, self.grads, self.norms, self.repeats = False, temper, [], [], 0         # the hooks act inside `step` only
        self.hq: dict[str, Tensor] = {}
        for b in blocks:
            self.handles.append(b.module.register_forward_pre_hook(self._pre(b), with_kwargs=True))
            self.handles.append(b.module.register_forward_hook(self._post(b)))
            if b.reads_text:
                self.handles.append(b.linear(b.inputs[0]).register_forward_pre_hook(self._query(b)))

    def pick(self, b: Block, t: Tensor) -> Tensor:
        """The visual tokens, as (tokens, d)."""
        t = t.detach()
        return t.reshape(-1, t.shape[-1]) if b.comp == "enc" else t[self.mask]

    def _backward(self, signal: Tensor) -> None:
        """The backward pass of one draw, and its gradients to the sums."""
        for k in range(11):
            up = self.up / 16 ** k
            (up * signal).backward(retain_graph=True)
            if self._flush(up):
                return
            self.repeats += 1
        raise FloatingPointError("a gradient is not finite, however small the signal")

    def _flush(self, up: float) -> bool:
        """Hands over the gradients of a signal multiplied by `up`; none of them, and False, if one is not finite."""
        grads, self.grads = self.grads, []
        self.hq.clear()
        size = [float((g.float() ** 2).sum()) for _, _, g, _ in grads]
        if not all(map(math.isfinite, size)):
            return False
        logs = [math.log(n) for n, (_, kind, *_) in zip(size, grads) if kind == "g" and n > 0]
        energy = math.exp(sum(logs) / len(logs)) / up ** 2 if logs else 1.0
        self.norms.append(energy)
        c = energy ** (-self.temper / 2) / up
        while grads:
            b, kind, g, q = grads.pop()
            if kind == "g":
                self.on_g(b, c * g.float())
            else:
                self.on_h(b, c * g.float(), None if q is None else c * q.float())
        return True

    def _pre(self, b: Block):
        def hook(_, args, kwargs):
            if not self.live:
                return None
            named = "hidden_states" in kwargs
            x = kwargs["hidden_states"] if named else args[0]
            c = x.view_as(x) if x.requires_grad else x.detach().requires_grad_(True)
            self.on_x(b, self.pick(b, x).float())
            c.register_hook(lambda h: self.grads.append((b, "h", self.pick(b, h), self.hq.pop(b.key, None))))
            if named:
                return args, kwargs | {"hidden_states": c}
            return (c, *args[1:]), kwargs
        return hook

    def _query(self, b: Block):
        def hook(_, args):
            if not self.live:
                return None
            c = args[0].view_as(args[0])                             # the queries' own use of x
            c.register_hook(lambda h: self.hq.__setitem__(b.key, self.pick(b, h)))
            return (c,)
        return hook

    def _post(self, b: Block):
        def hook(_, __, out):
            if not self.live:
                return
            y = out[0] if isinstance(out, tuple) else out
            self.on_y(b, self.pick(b, y).float())
            y.register_hook(lambda g: self.grads.append((b, "g", self.pick(b, g), None)))
        return hook

    def on_x(self, b, x): ...

    def on_y(self, b, y): ...

    def on_g(self, b, g): ...

    def on_h(self, b, h, hq): ...

    def step(self, model, inputs: dict, visual: Tensor, draws: int = 0, positions: int = 1,
             generator: torch.Generator | None = None) -> float:
        """visual: (1, T) mask of the tokens that take the lane.

        draws > 0: no labels. With p the model's distribution at each of the last
        `positions` positions, a draw backpropagates the sum over them of
        v = sqrt(p) e - p (sqrt(p) . e), e random sign vectors, divided by the
        square root of their number. E[v v'] = diag(p) - p p', so the squared
        directional derivatives estimate twice the second-order KL divergence to
        this very model, averaged over the positions.

        draws = 0: the gradient of the cross-entropy of `inputs["labels"]` (-100: not an answer token).

        Returns the mean entropy of p, or the loss.
        """
        self.mask, self.live = visual, True
        prompt = {k: v for k, v in inputs.items() if k != "labels"}
        with torch.enable_grad():
            if draws == 0:
                z = last_logits(model, prompt, visual.shape[1])[0].float()
                loss = fn.cross_entropy(z[:, :-1].flatten(0, 1), inputs["labels"][:, 1:].flatten())
                self._backward(loss)
                value = float(loss)
            else:
                z = last_logits(model, prompt, positions)[0][0].float()
                p = z.detach().softmax(-1)
                root = p.sqrt()
                for _ in range(draws):
                    e = 2.0 * torch.randint(0, 2, p.shape, generator=generator).to(p) - 1.0
                    v = root * e - p * (root * e).sum(-1, keepdim=True)
                    self._backward((v * z).sum() / positions ** 0.5)
                value = float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean())
        self.live = False
        self.samples += 1
        self.draws += max(draws, 1)
        return value

    @property
    def mean_energy(self) -> float:
        """What gives tempered squares of gradients the mean energy of the plain ones back."""
        n = torch.tensor(self.norms, dtype=torch.float64)
        return float(n.sum() / (n ** (1 - self.temper)).sum())

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


class Moments(Probe):
    """Sums over the visual tokens of the calibration set, one set per block.

    mx, my      x, y
    xx, yy, xy  x'x, y'y, x'y
    gg          g'g
    hh          h'h, all the projections that read x
    kk          h'h through the keys and values only (attention blocks of the language model)

    No matrix is larger than d x d, whatever the hidden width of the block.

    With `entry`, the language model, `rows` also keeps for every prompt what the salience is fitted to: its visual
    tokens as they enter the language model (x) and their gradient energies |g|^2, |h|^2 of every one of its blocks
    (e, in the order of `names`).
    """

    def __init__(self, blocks: list[Block], entry=None, dtype=torch.float32, temper: float = 0.0, device=None, scale: float = 1.0):
        """device: where the sums are kept, if not where the model is (they may not fit beside it)."""
        super().__init__(blocks, temper, scale)
        self.sum, self.x, self.entry, self.rows, self.names = {}, {}, entry, [], []
        for b in blocks:
            kw = dict(device=device or b.linear(b.output).weight.device, dtype=dtype)
            grads = ("gg", "hh") + (("kk",) if b.reads_text else ())
            self.names += [(b.key, k) for k in grads if b.comp == "lm"]
            self.sum[b.key] = {"n": 0, "mx": torch.zeros(b.d, **kw), "my": torch.zeros(b.d, **kw)} | {
                k: torch.zeros(b.d, b.d, **kw) for k in ("xx", "yy", "xy", *grads)}
        if entry is not None:
            self.handles.append(entry.register_forward_pre_hook(self._enter, with_kwargs=True))

    def _enter(self, _, args, kwargs) -> None:
        if self.live:
            self.token = kwargs["inputs_embeds"].detach()[self.mask]

    def step(self, model, inputs, visual, **kw):
        self.energy = {}
        value = super().step(model, inputs, visual, **kw)
        if self.entry is not None:
            none = torch.zeros(len(self.token), device=self.token.device)
            self.rows.append({"x": self.token.half().cpu(), "e": torch.stack([self.energy.get(k, none) for k in self.names]).float().cpu()})
        return value

    def _add(self, b, name, a, c=None):
        t = self.sum[b.key][name]
        t += (a.T @ (a if c is None else c)).to(t)

    def _add_gradient(self, b, name, g):
        self._add(b, name, g)
        if self.entry is not None and b.comp == "lm":
            self.energy[b.key, name] = self.energy.get((b.key, name), 0.0) + (g * g).sum(1)

    def on_x(self, b, x):
        self.x[b.key] = x
        self.sum[b.key]["n"] += x.shape[0]
        self.sum[b.key]["mx"] += x.sum(0).to(self.sum[b.key]["mx"])
        self._add(b, "xx", x)

    def on_y(self, b, y):
        self.sum[b.key]["my"] += y.sum(0).to(self.sum[b.key]["my"])
        self._add(b, "yy", y)
        self._add(b, "xy", self.x.pop(b.key), y)

    def on_g(self, b, g):
        self._add_gradient(b, "gg", g)

    def on_h(self, b, h, hq):
        self._add_gradient(b, "hh", h)
        if hq is not None:
            self._add_gradient(b, "kk", h - hq)

    def close(self) -> dict:
        """The sums on the CPU. They move one block at a time: on cards that share the CPU's memory, two copies may not fit."""
        self.remove()
        out, of = {}, {k: self.mean_energy for k in ("gg", "hh", "kk")}
        for key in list(self.sum):
            out[key] = {a: v.mul_(of.get(a, 1.0)).float().cpu() if torch.is_tensor(v) else v for a, v in self.sum.pop(key).items()}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"samples": self.samples, "draws": self.draws, "blocks": out}
