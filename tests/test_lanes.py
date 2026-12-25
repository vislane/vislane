"""Calibration, closed forms, budget and lanes, on tiny random models."""

import itertools

import pytest
import torch
from reference import PlainLanes
from tiny import FAMILIES, IMG, tiny

from vislane.blocks import blocks_of
from vislane.budget import Option, allocate, exact, hull, options, plan, sizes, stored
from vislane.encoder import EncoderLanes
from vislane.lanes import Lanes, build
from vislane.moments import Moments, Probe
from vislane.salience import DecoderAttention, fit, later, parts, second_layer
from vislane.solve import Solution

BOTH = ("enc", "lm")
D = torch.float64
THREE = (0.2, 0.3, 0.5)


def collect(vlm, sample, n=40, draws=0, temper=0.0):
    blocks = blocks_of(vlm, BOTH)
    m, gen = Moments(blocks, vlm.lm, dtype=D, temper=temper), torch.Generator().manual_seed(0)
    look = DecoderAttention(vlm, second_layer(len(vlm.lm.layers)))
    for i in range(n):
        inp = sample(i)
        look.mask, look.last = inp["input_ids"] == IMG, inp["input_ids"].shape[1] - 1
        m.step(vlm.model, inp, look.mask, draws=draws, generator=gen)
        m.rows[-1]["a"] = look.features
    look.remove()
    return blocks, m.close() | {"names": m.names, "rows": m.rows}


def solve(blocks, st, damp=1e-6, **kw):
    """The solutions, with the energies ranked by the salience fitted to the same calibration."""
    out, rows = {b.key: Solution(st["blocks"][b.key], st["samples"], st["draws"], damp=damp, **kw) for b in blocks}, st["rows"]
    second = second_layer(1 + max(int(k.split(".")[1]) for k, _ in st["names"]))
    after = torch.tensor([later(int(k.split(".")[1]), k.split(".")[2], second) for k, _ in st["names"]])
    (w, first), (w2, again) = fit(rows, ("x",), ~after), fit(rows, ("x", "a"), after)
    st["w"] = {"w": w, "layer": second, "w_x": w2[:len(w)], "w_a": w2[len(w):]}
    for s in out.values():
        s.parts = {}
    for (key, kind), p in zip(st["names"], torch.where(after[:, None], parts(rows, again), parts(rows, first))):
        if key in out:
            out[key].parts[kind] = p
    return out


def outputs(vlm, inp, **kw):
    return vlm.model(**{k: v for k, v in inp.items() if k != "labels"}, use_cache=False, **kw).logits


# calibration

@pytest.mark.parametrize("family", FAMILIES)
def test_input_gradients_sum_over_the_projections(family):
    """hh and kk are the second moments of sum_k g_k W_k', over all projections and over keys and values."""
    vlm, sample = tiny(family)
    for b in blocks_of(vlm, BOTH):
        grads, inp = {}, sample(1)
        vis = inp["input_ids"] == IMG

        def watch(n):
            def hook(_, __, out):                                    # must return None: a value replaces the output
                if out.requires_grad:
                    out.register_hook(lambda g: grads.__setitem__(n, g))
            return hook
        hooks = [b.linear(n).register_forward_hook(watch(n)) for n in b.inputs]
        m = Moments([b], dtype=D)
        m.step(vlm.model, inp, vis)
        st = m.close()["blocks"][b.key]
        [h.remove() for h in hooks]
        pick = (lambda t: t.reshape(-1, t.shape[-1])) if b.comp == "enc" else (lambda t: t[vis])
        parts = {n: pick(grads[n]) @ b.linear(n).weight for n in b.inputs}
        h = sum(parts.values())
        assert torch.allclose(st["hh"], h.T @ h, rtol=1e-4, atol=1e-10)
        assert ("kk" in st) == b.reads_text
        if b.reads_text:
            h = h - parts[b.inputs[0]]
            assert torch.allclose(st["kk"], h.T @ h, rtol=1e-3, atol=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
def test_records_of_the_tokens(family):
    """Per prompt: the visual tokens at the entry of the language model, and energies that add up to the traces."""
    vlm, sample = tiny(family)
    seen, inp = [], sample(2)
    h = vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.append(k["inputs_embeds"].detach()), with_kwargs=True)
    blocks, st = collect(vlm, sample, n=3, draws=2)
    h.remove()
    assert len(st["rows"]) == 3 and torch.allclose(st["rows"][2]["x"].float(), seen[2][inp["input_ids"] == IMG], atol=1e-3)
    total = sum(r["e"].double().sum(1) for r in st["rows"])
    assert len(total) == len(st["names"]) == 5 * len(vlm.lm.layers)
    for (key, kind), t in zip(st["names"], total):
        assert t == pytest.approx(float(st["blocks"][key][kind].trace()), rel=1e-4, abs=1e-12)
    s, b = solve(blocks, st)["lm.0.attn"], st["blocks"]["lm.0.attn"]
    got = s.groups(THREE)
    assert sum(g.tokens for g in got) == pytest.approx(b["n"] / 3)
    for k in ("inputs", "kv", "out"):
        assert sum(getattr(g, k) for g in got) == pytest.approx(1)


@pytest.mark.parametrize("positions", [1, 3])
def test_draws_estimate_the_kl(positions):
    """The mean squared directional derivative along the draws is 2 KL(p || p_moved) for a small change of the model."""
    vlm, sample = tiny("llava")
    b, inp = blocks_of(vlm, ("enc",))[0], sample(5)
    torch.manual_seed(1)
    step = 1e-2 * torch.randn(16, b.d)                               # change of the block's output, one row per patch

    class Along(Probe):
        total = 0.0

        def on_g(self, _, g):
            self.total += float((g[-16:] * step).sum()) ** 2
    probe, n = Along([b]), 4000
    probe.step(vlm.model, inp, inp["input_ids"] == IMG, draws=n, positions=positions, generator=torch.Generator().manual_seed(0))
    probe.remove()
    run = lambda: outputs(vlm, inp)[0, -positions:].double().log_softmax(-1)

    def move(_, __, out):
        y = out[0].clone()
        y[0, -16:] += step
        return (y, *out[1:])
    with torch.no_grad():
        ref = run()
        h = b.module.register_forward_hook(move)
        new = run()
        h.remove()
    kl = float((ref.exp() * (ref - new)).sum(-1).mean())
    assert probe.draws == n and probe.total / n == pytest.approx(2 * kl, rel=0.1)


def test_tempering_weights_whole_prompts():
    """Tempered sums are sums of the prompts' own, each divided by the root of its energy, with the mean energy unchanged."""
    vlm, sample = tiny("llava")
    grads = ("gg", "hh", "kk")
    each = [collect(vlm, lambda i, j=j: sample(j), n=1)[1]["blocks"] for j in range(4)]
    names = [k for k in each[0] if not k.startswith(f"lm.{len(vlm.lm.layers) - 1}")]
    norm = [torch.stack([e[k]["gg"].trace().log() for k in names]).mean().exp() for e in each]
    got, scale = collect(vlm, sample, n=4, temper=0.5)[1]["blocks"], sum(norm) / sum(n ** 0.5 for n in norm)
    for k in names:
        for g in grads:
            if g in got[k]:
                want = scale * sum(e[k][g] / n ** 0.5 for e, n in zip(each, norm))
                assert torch.allclose(got[k][g], want, rtol=1e-3, atol=1e-5 * float(want.abs().max()))
        assert torch.allclose(got[k]["xx"], sum(e[k]["xx"] for e in each), rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("draws", [0, 2])
def test_scaled_signal_gives_the_same_sums(draws):
    """Also when the scale makes the gradients overflow at first."""
    vlm, sample = tiny("llava")
    sums = []
    for scale in (1.0, 1024.0, 1e24):
        m = Moments(blocks_of(vlm), vlm.lm, dtype=D, temper=0.5, scale=scale)
        for i in range(3):
            inp = sample(i)
            m.step(vlm.model, inp, inp["input_ids"] == IMG, draws=draws, generator=torch.Generator().manual_seed(i))
        assert (m.repeats > 0) == (scale == 1e24) and len(m.norms) == 3 * max(draws, 1)
        sums.append((m.close()["blocks"], m.rows))
    a, ra = sums[0]
    for b, rb in sums[1:]:
        for k in a:
            for g in a[k]:
                assert g == "n" or torch.allclose(a[k][g], b[k][g], rtol=1e-3, atol=1e-6 * float(a[k][g].abs().max()))
        assert all(torch.allclose(x["e"], y["e"], rtol=1e-3) for x, y in zip(ra, rb))


def test_a_gradient_that_is_not_finite_stops_the_calibration():
    """One that only one block's input sees must not slip through, nor sums that hold one."""
    vlm, sample = tiny("llava")
    m, inp = Moments(blocks_of(vlm), vlm.lm, dtype=D), sample(0)
    h = vlm.lm.layers[0].self_attn.k_proj.register_full_backward_hook(lambda _, g, __: (g[0] * float("nan"),))
    with pytest.raises(FloatingPointError, match="not finite"):
        m.step(vlm.model, inp, inp["input_ids"] == IMG, draws=1)
    h.remove()
    st = collect(vlm, sample, n=2)[1]["blocks"]["lm.1.attn"]
    st["hh"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="hh"):
        Solution(st, 2, 2)


def test_hooks_rest_outside_a_step():
    vlm, sample = tiny("llava")
    m, inp = Moments(blocks_of(vlm, BOTH), dtype=D), sample(0)
    with torch.no_grad():
        vlm.model.generate(**{k: v for k, v in inp.items() if k != "labels"}, max_new_tokens=3, do_sample=False)
    assert all(s["n"] == 0 for s in m.sum.values())
    m.step(vlm.model, inp, inp["input_ids"] == IMG, draws=1)
    assert all(s["n"] > 0 for s in m.sum.values()) and not m.live and not m.hq and not m.grads


# closed forms

@pytest.mark.parametrize("family", FAMILIES)
def test_tails_are_the_losses_of_the_factors(family):
    vlm, sample = tiny(family)
    blocks, st = collect(vlm, sample, draws=2)
    sols = solve(blocks, st)
    for b in blocks:
        s, y = sols[b.key], st["blocks"][b.key]
        if s.dead:                                                   # nothing reads the last layer's visual tokens
            assert b.comp == "lm" and b.layer == len(vlm.lm.layers) - 1
        x, eye = s.l @ s.l.T, torch.eye(b.d, dtype=D)
        for r in (0, 3, 7):
            for kv in (False, True)[: 1 + b.reads_text]:
                names = b.inputs[1:] if kv else b.inputs
                f = s.factors("kv" if kv else "in", r, [b.linear(n) for n in names])
                back, tail = (s.kv_b, s.tail_kv) if kv else (s.in_b, s.tail_in)
                p, h = eye - f.a @ back[:r], y["kk" if kv else "hh"].double() / st["draws"]
                assert torch.allclose((s.l.T @ p @ h @ p.T @ s.l).trace(), tail[r], rtol=1e-6, atol=1e-14)
                assert torch.allclose(f.b, back[:r] @ torch.cat([b.linear(n).weight.T.double() for n in names], 1))
            if s.dead:
                continue
            g, q = s.r @ s.r.T, eye - s.out_a[:, :r] @ s.out_b[:r]
            f = s.factors("out", r, [b.linear(b.output)])
            assert torch.allclose(f.a @ f.b, b.linear(b.output).weight.T.double() @ (eye - q))
            cov = y["yy"].double() / y["n"] - torch.outer(s.my, s.my)
            assert torch.allclose((q.T @ cov @ q @ g).trace(), s.tail_out[r], rtol=1e-5, atol=1e-12)
            f = s.factors("sur", r)
            cross, t = y["xy"].double() / y["n"] - torch.outer(s.mx, s.my), f.a @ f.b
            e = cov - cross.T @ t - t.T @ cross + t.T @ x @ t
            assert torch.allclose((e @ g).trace(), s.tail_sur[r], rtol=1e-3, atol=1e-10)


def test_smaller_ranks_are_slices():
    """The biases of every rank come from the factors of the largest, and all of them keep the mean of the output."""
    vlm, sample = tiny("qwen2_vl")                                   # its queries, keys and values have biases
    blocks, st = collect(vlm, sample)
    sols = solve(blocks, st)
    for b in blocks:
        s, inputs = sols[b.key], [b.linear(n) for n in b.inputs]
        kinds = {"in": inputs, "out": [b.linear(b.output)], "sur": []} | ({"kv": inputs[1:]} if b.reads_text else {})
        for kind, linears in kinds.items():
            if s.dead and kind in ("out", "sur"):
                continue
            big = s.factors(kind, 9, linears)
            for r in (0, 2, 9):
                small = s.factors(kind, r, linears)
                assert torch.allclose(big.bias(r), small.bias(r)) and torch.allclose(big.a[:, :r] @ big.b[:r], small.a @ small.b)
                if kind in ("in", "kv"):
                    want = torch.cat([s.mx @ l.weight.T.double() + (0 if l.bias is None else l.bias.double()) for l in linears])
                    assert torch.allclose((s.mx @ small.a) @ small.b + small.bias(r), want)
                if kind == "sur":
                    assert torch.allclose((s.mx @ small.a) @ small.b + small.bias(r), s.my)


def test_surrogate_is_optimal_among_maps_of_its_rank():
    vlm, sample = tiny("idefics3")
    blocks, st = collect(vlm, sample)
    b = blocks[1]
    s, y = solve([b], st)[b.key], st["blocks"][b.key]
    x, g = s.l @ s.l.T, s.r @ s.r.T
    cov, cross = y["yy"].double() / y["n"] - torch.outer(s.my, s.my), y["xy"].double() / y["n"] - torch.outer(s.mx, s.my)
    loss = lambda t: ((cov - cross.T @ t - t.T @ cross + t.T @ x @ t) @ g).trace()
    a, w = (lambda f: (f.a, f.b))(s.factors("sur", 4))
    best, gen = loss(a @ w), torch.Generator().manual_seed(0)
    for scale in (1e-3, 1e-2, 1e-1):
        for _ in range(20):
            da, dw = (torch.randn(m.shape, generator=gen, dtype=D) * m.std() * scale for m in (a, w))
            assert loss((a + da) @ (w + dw)) >= best - 1e-12


def test_isotropic_metric_gives_the_activation_optimum():
    vlm, sample = tiny("idefics3")
    blocks, st = collect(vlm, sample)
    b = blocks[0]
    y = st["blocks"][b.key]
    plain, iso = (Solution(y, st["samples"], st["draws"], damp=1e-6, isotropic=i, grams=(b.gram(), None)) for i in (False, True))
    w = torch.cat([b.linear(n).weight.T.double() for n in b.inputs], 1)
    err = lambda s, r: (((torch.eye(b.d, dtype=D) - s.in_a[:, :r] @ s.in_b[:r]) @ w).T @ plain.l).pow(2).sum()
    for r in (2, 5, 9):
        best = torch.linalg.svdvals(plain.l.T @ w)[r:].pow(2).sum()
        assert torch.allclose(err(iso, r), best, rtol=1e-6) and err(plain, r) >= best * (1 - 1e-9)


# budget

def test_hull_and_allocation():
    o = lambda c, l: Option(c, l, {"c": c})
    h = hull([o(10, 0), o(9, 0.5), o(8, 0.1), o(4, 1), o(5, 3), o(0, 9)])
    assert [x.cost for x in h] == [10, 8, 4, 0]
    a = allocate({"a": h, "b": hull([o(10, 0), o(5, 0.05), o(0, 100)])}, 13)
    assert (a["a"].cost, a["b"].cost) == (8, 5)
    assert allocate({"a": h}, 100)["a"].loss == 0


def test_exact_allocation_matches_enumeration():
    g = torch.Generator().manual_seed(0)
    units = [[Option(float(c), float(l)) for c, l in torch.rand(9, 2, generator=g)] for _ in range(3)]
    for budget in (0.2, 0.6, 1.0, 1.7):
        every = [c for c in itertools.product(*units) if sum(o.cost for o in c) <= budget]
        got = exact(units, budget)
        if every:
            assert sum(o.cost for o in got) <= budget * (1 + 1e-9)
            assert sum(o.loss for o in got) == pytest.approx(min(sum(o.loss for o in c) for c in every))
        else:
            assert sum(o.cost for o in got) == pytest.approx(sum(min(o.cost for o in u) for u in units))


@pytest.mark.parametrize("family", FAMILIES)
def test_costs_agree_with_the_cost_model(family):
    """The options' costs are those of vislane.cost, which the tables use."""
    from vislane.cost import LM
    vlm, sample = tiny(family)
    blocks, st = collect(vlm, sample)
    sols, c, mine = solve(blocks, st), vlm.lm.config, [b for b in blocks if b.comp == "lm"]
    lm = LM(c.num_hidden_layers, c.hidden_size, c.hidden_size, c.num_key_value_heads * c.hidden_size // c.num_attention_heads,
            c.intermediate_size)
    n = sols["lm.0.attn"].tokens
    for b in mine:
        for o in options(b, sols[b.key], total=30):
            assert o.cost == pytest.approx(lm.block(b.kind, o.conf, n, 30))
    for fractions in ((1.0,), THREE):
        chosen, loss, share = plan(mine, sols, 0.4, 8, fractions)
        assert share <= 0.4 and loss == pytest.approx(sum(o.loss for c in chosen.values() for o in c))
        confs = {k: [o.conf for o in c] for k, c in chosen.items()}
        assert lm.prompt(n, 8, confs, fractions)["visual"] == pytest.approx(share * lm.prompt(n, 8)["visual"])
        even, more, got = plan(mine, sols, share, 8, fractions, uniform=True)
        assert got <= share * (1 + 1e-9)
        small = plan(mine, sols, 0.4, 8, fractions, cap=0.3)[0]
        assert all(sum(sizes(b, o.conf).values()) <= 0.3 * b.d * (sum(b.widths) + b.hidden) for b in mine for o in small[b.key])
        for b, shape in zip(mine, lm.blocks(), strict=True):         # the same shapes and options without the weights
            assert (b.key, b.d, b.widths, b.hidden, b.reads_text) == (shape.key, shape.d, shape.widths, shape.hidden, shape.reads_text)
            made = build(b, sols[b.key], chosen[b.key])
            size = sum(t.numel() for k in ("in", "kv", "out", "sur") if made and k in made for t in made[k])
            assert size == stored(shape, chosen[b.key])


# lanes

def every(conf):
    """The same configuration for the three groups of every block."""
    return lambda b, s: [Option(0, 0, conf(b, s))] * 3


DENSE = {"mode": "dense"}
FULL = every(lambda b, s: DENSE if s.dead else {"mode": "fact", "r_in": b.d, "r_out": b.d})
SUR = lambda r, kv: lambda b, s: {"mode": "sur", "r": r, "r_kv": kv if b.reads_text else None}
FACT = lambda i, o: lambda b, s: {"mode": "fact", "r_in": i, "r_out": o}
mix = lambda *f: lambda b, s: [Option(0, 0, g(b, s)) for g in f]
PLANS = {
    "surrogate": every(SUR(2, 3)),
    "skip": every(SUR(0, None)),
    "factors": every(lambda b, s: {"mode": "fact", "r_in": 5 if b.layer else None, "r_out": 4}),
    "inputs": every(FACT(3, None)),
    "widths": mix(FACT(9, 7), FACT(4, 7), FACT(2, 3)),
    "each mode": mix(lambda b, s: DENSE, FACT(5, None), SUR(3, 2)),
    "bare": mix(FACT(None, 6), SUR(4, None), SUR(0, 0)),
    "upside down": mix(SUR(1, 2), lambda b, s: DENSE, FACT(6, 5)),
    "some layers": lambda b, s: mix(FACT(6, 4), SUR(2, 2), SUR(0, 0))(b, s) if b.layer != 1 else [Option(0, 0, DENSE)] * 3,
}


def unpatch(blocks):
    for b in blocks:
        for m in [b.module] + [b.linear(n) for n in (*b.inputs, b.output)]:
            m.__dict__.pop("forward", None)


def language(family):
    vlm, sample = tiny(family)
    blocks, st = collect(vlm, sample)
    blocks = [b for b in blocks if b.comp == "lm"]
    sols = solve(blocks, st)
    return vlm, sample, blocks, sols, st["w"]


@pytest.mark.parametrize("family", FAMILIES)
def test_full_rank_and_text(family):
    """Full rank reproduces the model; text before the image, text-only prompts and the unselected model are untouched."""
    vlm, sample, blocks, sols, w = language(family)
    sols = {k: Solution.from_state(s.state()) for k, s in sols.items()}
    inp = sample(99)
    vis, text = inp["input_ids"] == IMG, dict(input_ids=inp["input_ids"][:, -5:], attention_mask=torch.ones(1, 5, dtype=torch.long))
    first = int(vis[0].nonzero()[0])
    with torch.no_grad():
        ref, ref_text, lanes = outputs(vlm, inp), outputs(vlm, text), Lanes(vlm, blocks)
        lanes.add("full", {b.key: FULL(b, sols[b.key]) for b in blocks}, sols, THREE, w)
        for n, f in PLANS.items():
            lanes.add(n, {b.key: f(b, sols[b.key]) for b in blocks}, sols, THREE, w)
        lanes.mask = vis
        assert torch.equal(outputs(vlm, inp), ref)
        lanes.select("full")
        assert torch.allclose(outputs(vlm, inp), ref, atol=2e-3)
        for n in PLANS:
            lanes.select(n)
            lanes.mask = vis
            out = outputs(vlm, inp)
            assert not torch.allclose(out, ref, atol=1e-4), n
            assert torch.allclose(out[:, :first], ref[:, :first], atol=1e-6)
            lanes.mask = torch.zeros_like(text["input_ids"], dtype=torch.bool)
            assert torch.equal(outputs(vlm, text), ref_text)


@pytest.mark.parametrize("rank", ["question", "token", "attention"])
@pytest.mark.parametrize("family", FAMILIES)
def test_lanes_match_the_plain_implementation(family, rank):
    vlm, sample, blocks, sols, w = language(family)
    one, two = sample(3), sample(4)
    pair = {k: torch.cat([one[k], two[k]]) for k in one}
    moved = {k: v.clone() for k, v in pair.items()}                  # second row: the image starts one token earlier
    moved["input_ids"][1] = moved["input_ids"][1].roll(-1)
    padded = {k: v.clone() for k, v in pair.items()}
    padded["attention_mask"][1, :2] = 0
    fast = Lanes(vlm, blocks)
    for n, f in PLANS.items():
        fast.add(n, {b.key: f(b, sols[b.key]) for b in blocks}, sols, THREE,
                 {"question": w, "token": {"w": w["w"]}, "attention": "attention"}[rank])
    fast.remove()
    variants, out = fast.variants, {}
    with torch.no_grad():
        for cls in (PlainLanes, Lanes):
            lanes = cls(vlm, blocks)
            if cls is Lanes:
                for n, v in variants.items():
                    lanes.load(n, v)
            lanes.variants = variants
            for tag, inp in (("one", one), ("pair", pair), ("moved", moved), ("padded", padded)):
                rows = len(inp["input_ids"])
                for n in (None, *PLANS):
                    lanes.mask = inp["input_ids"] == IMG
                    lanes.select(n)
                    got = vlm.model(**{k: v for k, v in inp.items() if k != "labels"}, use_cache=True)
                    step = vlm.model(input_ids=torch.full((rows, 1), 9), past_key_values=got.past_key_values,
                                     attention_mask=torch.cat([inp["attention_mask"], torch.ones(rows, 1, dtype=torch.long)], 1),
                                     cache_position=torch.tensor([inp["input_ids"].shape[1]]))
                    keep = inp["attention_mask"].bool()              # padded positions have no defined output
                    out.setdefault((tag, n), []).append((got.logits[keep], step.logits))
            lanes.remove()
            unpatch(blocks)
    for key, ((a, sa), (b, sb)) in out.items():
        assert torch.allclose(a, b, atol=3e-5), key
        assert torch.allclose(sa, sb, atol=3e-5), key


@pytest.mark.parametrize("family", ["llava", "qwen2_vl"])
def test_shared_products_change_nothing(family):
    """Whether neighbouring lanes go through one product or several, the tokens get the same updates."""
    vlm, sample, blocks, sols, w = language(family)
    lanes = Lanes(vlm, blocks)
    for n, f in PLANS.items():
        lanes.add(n, {b.key: f(b, sols[b.key]) for b in blocks}, sols, THREE, w)
    pair = {k: torch.cat([sample(3)[k], sample(4)[k]]) for k in sample(3)}
    lanes.mask, out, products, own = pair["input_ids"] == IMG, {}, {}, torch.addmm

    def count(*a, **k):
        products[lanes.launch] = products.get(lanes.launch, 0) + 1
        return own(*a, **k)
    torch.addmm = count
    try:
        with torch.no_grad():
            for lanes.launch in (0, 3e2, float("inf")):
                for n in PLANS:
                    lanes.select(n)
                    out.setdefault(n, []).append(outputs(vlm, pair))
    finally:
        torch.addmm = own
    assert products[0] > products[3e2] > products[float("inf")]
    for n, (a, *others) in out.items():
        assert all(torch.allclose(a, b, atol=1e-5) for b in others), n


def test_one_prompt_does_not_depend_on_its_batch():
    vlm, sample, blocks, sols, w = language("llava")
    lanes, rows = Lanes(vlm, blocks), [sample(i) for i in range(3)]
    lanes.add("a", {b.key: PLANS["each mode"](b, None) for b in blocks}, sols, THREE, w)
    lanes.select("a")

    def run(inp):
        lanes.mask = inp["input_ids"] == IMG
        return outputs(vlm, inp)
    with torch.no_grad():
        batch = run({k: torch.cat([r[k] for r in rows]) for k in rows[0]})
        assert torch.allclose(batch, torch.cat([run(r) for r in rows]), atol=1e-5)


def test_saved_variant_loads(tmp_path):
    vlm, sample, blocks, sols, w = language("llava")
    lanes, inp = Lanes(vlm, blocks), sample(7)
    lanes.add("a", {b.key: PLANS["widths"](b, None) for b in blocks}, sols, THREE, w)
    torch.save(lanes.variants["a"], tmp_path / "v.pt")
    lanes.load("b", torch.load(tmp_path / "v.pt", weights_only=True))
    lanes.mask = inp["input_ids"] == IMG
    with torch.no_grad():
        lanes.select("a")
        ref = outputs(vlm, inp)
        lanes.select("b")
        assert torch.equal(outputs(vlm, inp), ref)


def test_factors_survive_half_precision():
    """Tiny gradients make the solver's factors span many orders of magnitude; the built ones must not."""
    from vislane.lanes import balance
    vlm, sample = tiny("llava")
    blocks, st = collect(vlm, sample)
    for v in st["blocks"].values():
        for k in ("gg", "hh", "kk"):
            if k in v:
                v[k] = v[k].double() * 1e-14                         # gradients of the order of 1e-7
    blocks = [b for b in blocks if b.comp == "lm"]
    sols, lanes = solve(blocks, st), Lanes(vlm, blocks)
    b = next(b for b in blocks if b.key == "lm.0.attn")
    a, w = (lambda f: (f.a, f.b))(sols[b.key].factors("out", 4, [b.linear(b.output)]))
    assert w.abs().max() > 65504                                     # the raw factor overflows
    a2, w2 = balance(a, w)
    assert torch.allclose(a2 @ w2, a @ w, rtol=1e-10)
    assert torch.allclose(a2.half().double() @ w2.half().double(), a @ w, atol=1e-3 * float((a @ w).abs().max()))
    vlm.model.half()
    for n, f in PLANS.items():
        lanes.add(n, {b.key: f(b, sols[b.key]) for b in blocks}, sols, THREE, st["w"])      # raises if a factor overflows


@pytest.mark.parametrize("family", FAMILIES)
def test_encoder_lanes(family):
    """Full rank reproduces the encoder; factors and surrogates give what the plain product gives."""
    vlm, sample = tiny(family)
    blocks, st = collect(vlm, sample)
    blocks = [b for b in blocks if b.comp == "enc"]
    sols, inp = solve(blocks, st), sample(11)
    single = lambda conf: {b.key: [Option(0, 0, conf(b))] for b in blocks}
    lanes = EncoderLanes(blocks)
    lanes.add("full", single(lambda b: {"mode": "fact", "r_in": b.d, "r_out": b.d}), sols)
    lanes.add("factors", single(lambda b: {"mode": "fact", "r_in": 3, "r_out": 4}), sols)
    lanes.add("surrogate", single(lambda b: {"mode": "sur", "r": 2, "r_kv": None} if b.layer else {"mode": "dense"}), sols)
    with torch.no_grad():
        ref = outputs(vlm, inp)
        lanes.select("full")
        assert torch.allclose(outputs(vlm, inp), ref, atol=2e-3)
        got = {}
        for n in ("factors", "surrogate"):
            lanes.select(n)
            got[n] = outputs(vlm, inp)
        unpatch(blocks)
        hooks = []
        for b in blocks:                                             # the same maps written into the weights
            s = sols[b.key]
            if b.layer:
                f = s.factors("sur", 2)
                a, w, c = f.a, f.b, f.bias(2)

                def replace(_, args, kwargs, out, a=a, w=w, c=c):
                    x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    y = (c + (x.double() @ a) @ w).float()
                    return (y, *out[1:]) if isinstance(out, tuple) else y
                hooks.append(b.module.register_forward_hook(replace, with_kwargs=True))
        assert torch.allclose(outputs(vlm, inp), got["surrogate"], atol=1e-4)
        [h.remove() for h in hooks]
        for b in blocks:
            s = sols[b.key]
            f, o = s.factors("in", 3, [b.linear(n) for n in b.inputs]), s.factors("out", 4, [b.linear(b.output)])
            for n, w, c in zip(b.inputs, f.b.split(b.widths, 1), f.bias(3).split(b.widths)):
                b.linear(n).weight.data, b.linear(n).bias.data = (f.a @ w).T.float(), c.float()
            b.linear(b.output).weight.data, b.linear(b.output).bias.data = (o.a @ o.b).T.float(), o.bias(4).float()
        assert torch.allclose(outputs(vlm, inp), got["factors"], atol=1e-4)
