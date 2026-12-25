"""Closed-form replacements of a block at every rank.

Every replacement is a reduced-rank regression. For a map from v to a target u,
measured by the gradients' second moment G = R R' at u, the best map of rank r is
the truncated singular value decomposition in the metrics of v and G, and its
loss, E[((u - u_r) . g)^2] with tokens and factors taken as independent, is

    tr(G Cov(u | v)) + sum_{i > r} s_i .

A block has three of them, each with second moments of size d x d only:

    input projections   v = x, u = x W for all the projections that read x.
                        L L' = Cov(x), H = E[h'h], L'H L = U diag(s) U'
                        W_k ~ (L^-T U_r)(U_r' L' W_k)
    output projection   v = z (what it reads), u = y = z W_o.
                        R' Cov(y) R = V diag(s) V'
                        W_o ~ (W_o R V_r)(V_r' R^-1)
    surrogate           v = x, u = y, the whole update: B = Cov(x)^-1 Cov(x, y),
                        R' B' Cov(x) B R = Q diag(s) Q'
                        y ~ my + (x - mx)(B R Q_r)(Q_r' R^-1)

For the first two u is linear in v and the constant term vanishes. A surrogate of
rank 0 is the mean update: the block is skipped. Means are matched exactly by the
biases. The factors are nested: rank r takes the first r columns of `*_a` and the
first r rows of `*_b`, so that tokens served at different ranks share them.

Tokens are ranked by salience, and a group of them bears its part of the gradient
energy: at rank r its loss is that part of the loss of all the tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .blocks import Tensor
from .salience import BINS


@dataclass
class Group:
    """Some of the visual tokens: how many per calibration sample, and their parts of the three gradient energies."""
    tokens: float
    inputs: float
    kv: float
    out: float


def sym(m: Tensor) -> Tensor:
    return 0.5 * (m + m.T)


def cholesky(m: Tensor, damp: float) -> tuple[Tensor, Tensor]:
    """L and m + ridge = L L', the ridge starting at damp * mean(diag m) and growing until L exists."""
    eye = torch.eye(m.shape[0], dtype=m.dtype, device=m.device)
    scale = m.diagonal().mean().clamp_min(1e-30)
    while True:
        a = m + damp * scale * eye
        l, info = torch.linalg.cholesky_ex(a)
        if int(info) == 0 and bool(torch.isfinite(l).all()):
            return l, a
        damp = max(10 * damp, 1e-10)


def eig(m: Tensor) -> tuple[Tensor, Tensor]:
    """tail[r] = sum of all but the r largest eigenvalues, r = 0..d, and the eigenvectors, largest first."""
    ev, u = torch.linalg.eigh(sym(m))
    return torch.cat([ev.new_zeros(1), ev.clamp_min(0.0).cumsum(0)]).flip(0), u.flip(1)


class Solution:
    """Factors and losses of one block at every rank, from its `Moments`.

    tail_in, tail_kv, tail_out, tail_sur: losses per calibration sample (sums over
    its tokens) of truncating the input projections, the keys and values alone,
    the output projection, and of the surrogate.

    isotropic: replaces the gradients' second moments by isotropic ones of the
    same trace, so that the subspaces depend on the activations only (ablation).
    Then `grams` = (sum_k W_k W_k' over all input projections, and over keys and
    values).
    """

    KEEP = ("tokens", "dead", "mx", "my", "tail_in", "tail_kv", "tail_out", "tail_sur",
            "in_a", "in_b", "kv_a", "kv_b", "out_a", "out_b", "sur_a", "sur_b")
    parts: dict[str, Tensor] | None = None                          # hh, kk, gg: the energy by rank of salience (salience.parts)

    def __init__(self, st: dict, samples: int, draws: int, damp: float = 1e-4, isotropic: bool = False,
                 grams: tuple[Tensor, Tensor | None] | None = None):
        n = st["n"]
        self.tokens = n / samples
        m = {k: v.double() for k, v in st.items() if k != "n"}
        if bad := [k for k, v in m.items() if not bool(torch.isfinite(v).all())]:
            raise FloatingPointError(f"sums that are not finite: {', '.join(bad)}")
        self.mx, self.my = m["mx"] / n, m["my"] / n
        self.l, x = cholesky(sym(m["xx"] / n) - torch.outer(self.mx, self.mx), damp)
        y = sym(m["yy"] / n) - torch.outer(self.my, self.my)
        g, h = sym(m["gg"] / draws), sym(m["hh"] / draws)
        kv = sym(m["kk"] / draws) if "kk" in m else None
        self.dead = bool(g.diagonal().sum() <= 0)                   # the output never reaches the answer
        if isotropic:
            g = g.diagonal().mean() * torch.eye(len(g), dtype=g.dtype, device=g.device)
            h = h.trace() / grams[0].trace() * grams[0].to(h)
            kv = None if kv is None else kv.trace() / grams[1].trace() * grams[1].to(h)
        self.r = torch.eye(len(self.mx), dtype=x.dtype, device=x.device) if self.dead else cholesky(g, damp)[0]
        upper = lambda t, rhs: torch.linalg.solve_triangular(t.T, rhs, upper=True)      # t^-T rhs

        self.tail_in, u = eig(self.l.T @ h @ self.l)
        self.in_a, self.in_b = upper(self.l, u), u.T @ self.l.T
        self.tail_kv = self.kv_a = self.kv_b = None
        if kv is not None:
            self.tail_kv, u = eig(self.l.T @ kv @ self.l)
            self.kv_a, self.kv_b = upper(self.l, u), u.T @ self.l.T
        self.tail_out, v = eig(self.r.T @ y @ self.r)
        self.out_a, self.out_b = self.r @ v, upper(self.r, v).T
        ols = torch.cholesky_solve(m["xy"] / n - torch.outer(self.mx, self.my), self.l)
        fit = sym(ols.T @ x @ ols)
        self.tail_sur, q = eig(self.r.T @ fit @ self.r)
        self.sur_a, self.sur_b = ols @ self.r @ q, upper(self.r, q).T
        self.tail_sur = self.tail_sur + (self.r.T @ (y - fit) @ self.r).diagonal().sum().clamp_min(0.0)
        if self.dead:
            self.tail_out, self.tail_sur = torch.zeros_like(self.tail_out), torch.zeros_like(self.tail_sur)

    def state(self) -> dict:
        """What the later steps need, in single precision."""
        return {k: (v.float().cpu() if torch.is_tensor(v) else v) for k, v in ((k, getattr(self, k)) for k in self.KEEP)}

    @classmethod
    def from_state(cls, state: dict) -> "Solution":
        s = cls.__new__(cls)
        s.__dict__.update(state)
        return s

    def groups(self, fractions: tuple[float, ...]) -> list[Group]:
        """The visual tokens cut into these fractions, whole hundredths, most salient first."""
        if len(fractions) == 1:
            return [Group(self.tokens, 1.0, 1.0, 1.0)]
        edge, total, out = 0, 0.0, []
        for f in fractions:
            total += f
            stop = round(total * BINS)
            assert abs(total * BINS - stop) < 1e-6 and stop > edge, fractions
            of = lambda k: float(self.parts[k][edge:stop].sum()) if k in self.parts else 0.0
            out.append(Group(self.tokens * f, of("hh"), of("kk"), of("gg")))
            edge = stop
        assert edge == BINS, fractions
        return out

    def factors(self, kind: str, r: int, linears: list[nn.Linear] = ()) -> "Factors":
        """The factors of rank r of one kind, "in", "kv", "out" or "sur".

        linears: the projections that the kind replaces, whose weights and biases it needs; their outputs are side by side.
        """
        def move(t):                                                 # to where the weights are
            return t.to(linears[0].weight.device) if linears else t
        mx, my = move(self.mx), move(self.my)
        if kind == "sur":
            left, right = self.sur_a[:, :r], self.sur_b[:r]
            return Factors(left, right, mx @ left, my)
        own = torch.cat([torch.zeros(l.out_features).to(mx) if l.bias is None else l.bias.to(mx) for l in linears])
        if kind == "out":                                            # y ~ my + (y - my) P: the layer's own bias goes through P too
            p, right = move(self.out_a[:, :r]), move(self.out_b[:r])
            return Factors(linears[0].weight.T.to(p) @ p, right, (my - own) @ p, my)
        left, back = (move(t) for t in ((self.kv_a[:, :r], self.kv_b[:r]) if kind == "kv" else (self.in_a[:, :r], self.in_b[:r])))
        w = torch.cat([l.weight.T.to(left) for l in linears], 1)
        return Factors(left, back @ w, mx @ left, mx @ w + own)


@dataclass
class Factors:
    """v ~ (x a) b + bias. At a smaller rank r: the first columns of a, the first rows of b, and bias(r)."""
    a: Tensor
    b: Tensor
    mean: Tensor                                                     # the mean's coordinates in a
    full: Tensor

    def bias(self, r: int) -> Tensor:
        return self.full - self.mean[:r] @ self.b[:r]
