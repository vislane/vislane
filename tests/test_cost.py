from vislane.cost import MODELS, qkv_only


def test_shortv_convention():
    """ShortV reports 8.5, 16.6, 42.7 and 81.8 TFLOPs for the dense LLaVA models (Table 1)."""
    lm7, lm13 = MODELS["llava15_7b"][0], MODELS["llavanext_13b"][0]
    assert abs(2e-12 * lm7.prompt(576, 60)["total"] - 8.5) < 0.1
    assert abs(2e-12 * lm7.prompt(2880, 60)["total"] - 42.7) < 0.3
    assert abs(2e-12 * lm13.prompt(576, 60)["total"] - 16.6) < 0.2
    assert abs(2e-12 * lm13.prompt(2880, 60)["total"] - 81.8) < 0.8


def test_plans():
    lm = MODELS["llava15_7b"][0]
    dense = {f"lm.{l}.{k}": [{"mode": "dense"}] for l in range(32) for k in ("attn", "ffn")}
    a = lm.prompt(576, 60)
    assert lm.prompt(576, 60, dense) == a
    skip = {k: [{"mode": "sur", "r": 0, "r_kv": None}] for k in dense}
    s = lm.prompt(576, 60, skip)
    assert s["text"] == a["text"] and s["visual"] == 32 * 576 * 2 * 4096 ** 2       # keys and values remain
    half = lm.prompt(576, 60, {k: dense[k] + skip[k] for k in dense}, (0.25, 0.75))
    assert abs(half["visual"] - 0.25 * a["visual"] - 0.75 * s["visual"]) < 1e-9 * a["visual"]
    e, f, t = 4096, 11008, 636
    share = 3 * e * e / (4 * e * e + 3 * e * f + 2 * t * e)          # Q/K/V in the language model's work: 24 %
    assert abs(qkv_only("llava15_7b", 0.5, 576, 60) / a["total"] - (1 - 0.5 * share)) < 1e-12
