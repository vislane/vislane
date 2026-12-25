"""The ranking of the visual tokens: the fitted salience, and the attention scores it is compared with."""

import pytest
import torch
import torch.nn.functional as fn
from tiny import FAMILIES, IMG, tiny

from vislane.salience import BINS, DecoderAttention, EncoderAttention, energies, fit, parts, received, widths


def run(vlm, inp):
    with torch.no_grad():
        return vlm.model(**{k: v for k, v in inp.items() if k != "labels"}, use_cache=False)


@pytest.mark.parametrize("family", FAMILIES)
def test_scores_are_the_attention_of_the_encoder(family, monkeypatch):
    """The patches' scores come from the queries and keys that the model's own attention uses."""
    vlm, sample = tiny(family)
    s, calls, own = EncoderAttention(vlm), [], fn.scaled_dot_product_attention

    def spy(q, k, v, *args, **kw):
        calls.append((q, k))
        return own(q, k, v, *args, **kw)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    inp = sample(0)
    marked = inp["input_ids"] == IMG
    d = DecoderAttention(vlm, layer=1)
    d.mask, d.last = marked, inp["input_ids"].shape[1] - 2           # the last token of the prompt is an answer
    run(vlm, inp)
    q, k = calls[-2]                                                 # the second of three decoder layers
    late = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5)[0, :, -2, :-1].softmax(-1).mean(0)
    assert torch.allclose(d.values, late[marked[0, :-1]], rtol=1e-4) and d.mask is None
    q, k = (t if t.dim() == 4 else t[None] for t in calls[len(vlm.encoder_layers) - 1])
    c = vlm.class_tokens
    weights = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1).mean(1)
    assert torch.allclose(s.raw.flatten(), weights[:, : c or None, c:].mean(1).flatten(), rtol=1e-4)      # from the class token, if any
    assert len(s.values) == int(marked.sum())


@pytest.mark.parametrize("family", FAMILIES)
def test_a_token_gets_the_score_of_its_own_patches(family, monkeypatch):
    """Moving one patch's features moves exactly the tokens that its score reaches."""
    vlm, sample = tiny(family)
    s, inp, seen, move = EncoderAttention(vlm), sample(0), {}, {}
    vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.update(x=k["inputs_embeds"].detach().clone()), with_kwargs=True)
    c, marked = vlm.class_tokens, inp["input_ids"][0] == IMG

    def shift(_, __, out):
        y = (out[0] if isinstance(out, tuple) else out).clone(memory_format=torch.contiguous_format)
        if "at" in move:
            y.view(-1, y.shape[-1])[move["at"]] += torch.arange(y.shape[-1]).sin()     # not constant: a layer norm follows
        return (y, *out[1:]) if isinstance(out, tuple) else y
    vlm.encoder_layers[-1].register_forward_hook(shift)
    run(vlm, inp)
    ref, shape = seen["x"], s.raw.shape
    n = shape[-1] + c
    for tile, patch in ((0, 0), (0, 5), (1, 2), (2, 14)):
        if tile >= (shape[0] if len(shape) == 2 else 1):
            continue
        one = torch.zeros(shape)
        one[(tile, patch) if len(shape) == 2 else (patch,)] = 1.0
        monkeypatch.setattr(s, "patches", lambda _, one=one: EncoderAttention.patches(s, one))
        move["at"] = tile * n + c + patch
        run(vlm, inp)
        moved = (seen["x"] - ref).abs().amax(-1)[0]
        assert not moved[~marked].any()
        reached = (s.values > 0) & (s.values <= 1)                   # the separators of LLaVA-NeXT score above every patch
        assert torch.equal(moved[marked] > 1e-4, reached)


def test_chunks_do_not_change_the_scores():
    q, k = torch.randn(2, 3, 9, 4), torch.randn(2, 3, 10, 4)
    want = (q @ k.transpose(-1, -2) / 2).softmax(-1).mean((1, 2))
    for limit in (1, 100, 10 ** 9):
        assert torch.allclose(received(q, k, limit), want)


def test_widths_follow_the_ranking_of_each_row():
    mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    values = torch.tensor([.1, .5, .3, .4, .2, 5., 4., 3., 2., 1.])
    assert widths(mask, values, (0.2, 0.4, 0.4)).tolist() == [2, 0, 1, 1, 2, 0, 1, 1, 2, 2]
    assert widths(mask, None, (1.0,)).tolist() == [0] * 10
    n = 576                                                          # groups are unions of the calibration's bins
    one, v = torch.ones(1, n, dtype=torch.bool), torch.rand(n)
    fine, coarse = widths(one, v, (1 / BINS,) * BINS), widths(one, v, (0.02, 0.18, 0.3, 0.5))
    assert torch.equal(coarse, (fine >= 2).long() + (fine >= 20).long() + (fine >= 50).long())


def prompts(directions, n=200, d=12):
    """Per prompt n tokens whose energy grows with their component along the prompt's direction, in two blocks of different scale."""
    g, out = torch.Generator().manual_seed(0), []
    for w in directions:
        x = torch.randn(n, d, generator=g)
        e = (2 * x @ w + 0.1 * torch.randn(n, generator=g)).exp()
        out.append({"x": x, "e": torch.stack([1e-9 * e, 1e3 * e.flip(0)])})
    return out


def test_fit_finds_the_direction_of_the_energy():
    w = torch.nn.functional.normalize(torch.randn(12, generator=torch.Generator().manual_seed(1)), dim=0)
    rows = prompts([w] * 8)
    for r in rows:
        r["e"] = r["e"][:1]
    got, held_out = fit(rows, damp=1e-6)
    assert torch.nn.functional.cosine_similarity(got, w.double(), dim=0) > 0.999
    other, scores = fit([r | {"x": r["x"] if i % 2 else -r["x"]} for i, r in enumerate(rows)], damp=1e-6)
    for i, r in enumerate(rows):                                     # halves that disagree: each is scored by the other's fit
        assert torch.corrcoef(torch.stack([held_out[i], (r["x"] @ w).double()]))[0, 1] > 0.99
        assert torch.corrcoef(torch.stack([scores[i], (r["x"] @ w).double()]))[0, 1] < -0.99 or i % 2


def test_fit_joins_features_and_chooses_blocks():
    """A direction of x drives the first block, a second feature the other: each fit finds what drives the blocks it is for."""
    g, w, rows = torch.Generator().manual_seed(2), torch.eye(12)[3], []
    for _ in range(6):
        x, a = torch.randn(300, 12, generator=g), torch.randn(300, 4, generator=g)
        rows.append({"x": x, "a": a, "e": torch.stack([(2 * x @ w).exp(), (3 * a[:, 1]).exp()])})
    first, _ = fit(rows, ("x",), torch.tensor([True, False]))
    second, _ = fit(rows, ("x", "a"), torch.tensor([False, True]))
    assert first[3] > 10 * first[torch.arange(12) != 3].abs().max()
    assert second[13] > 10 * second[torch.arange(16) != 13].abs().max()


def test_energies_and_parts():
    rows = prompts([torch.eye(12)[0]] * 3)
    e = energies(rows)
    assert sum(float(v.sum()) for v in e) == pytest.approx(2)        # one per block, whatever its scale
    scores = [r["x"][:, 0] for r in rows]
    p = parts(rows, scores)
    assert torch.allclose(p.sum(1), torch.ones(2, dtype=torch.float64))
    top = sum(r["e"][:, s.argsort(descending=True)[:20]].double().sum(1) for r, s in zip(rows, scores))       # 10 % of 200
    assert torch.allclose(p[:, :10].sum(1), top / sum(r["e"].double().sum(1) for r in rows))
    assert p[0, :10].sum() > 0.5 > p[1, :10].sum()                   # the second block's energy ignores this ranking
