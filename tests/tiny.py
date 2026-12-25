"""Tiny random vision-language models for the tests, one per family, inside the real wrappers of vislane.models."""

import torch

from vislane import models

IMG = 5
FAMILIES = ["idefics3", "llava", "llava_next", "qwen2_vl"]


def tiny(family: str):
    """A random VLM with a few layers, and a function that draws a sample from a seed."""
    torch.manual_seed(0)
    text = dict(hidden_size=24, intermediate_size=40, num_hidden_layers=3, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=64, max_position_embeddings=256, pad_token_id=0)
    vision = dict(hidden_size=16, intermediate_size=36, num_attention_heads=2, image_size=32, patch_size=8)
    fixed, around = {}, ([], [])
    if family == "idefics3":                                         # 2 tiles of 4 x 4 patches, merged by 2 x 2
        from transformers import Idefics3Config, Idefics3ForConditionalGeneration as M
        cfg = Idefics3Config(text_config=text | {"model_type": "llama"}, scale_factor=2, image_token_id=IMG, pad_token_id=0,
                             vision_config=vision | {"num_hidden_layers": 2})
        cls, shape, n_img = models.SmolVLM, (1, 2, 3, 32, 32), 8
    elif family == "qwen2_vl":                                       # 4 x 8 patches, merged by 2 x 2
        from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration as M
        cfg = Qwen2VLConfig(text_config=text | {"rope_scaling": {"type": "mrope", "mrope_section": [1, 1, 1]}},
                            vision_config=dict(depth=2, embed_dim=16, hidden_size=24, num_heads=2, mlp_ratio=2, patch_size=4),
                            image_token_id=IMG, video_token_id=2, vision_start_token_id=3, vision_end_token_id=4)
        cls, shape, n_img, around = models.Qwen2VL, (32, 3 * 2 * 4 * 4), 8, ([3], [4])
        fixed = {"image_grid_thw": torch.tensor([[1, 4, 8]])}
    else:
        from transformers import CLIPVisionConfig, LlamaConfig
        kw = dict(vision_config=CLIPVisionConfig(**vision, num_hidden_layers=3, projection_dim=16), text_config=LlamaConfig(**text),
                  image_token_index=IMG, vision_feature_layer=-2)
        if family == "llava":
            from transformers import LlavaConfig, LlavaForConditionalGeneration as M
            cfg, cls, shape, n_img = LlavaConfig(**kw), models.Llava15, (1, 3, 32, 32), 16
        else:                                                        # the whole image, then 1 x 2 tiles: 2 rows of 8 without padding
            from transformers import LlavaNextConfig, LlavaNextForConditionalGeneration as M
            cfg, cls = LlavaNextConfig(**kw, image_grid_pinpoints=[[32, 64], [64, 32], [64, 64]]), models.LlavaNext
            shape, n_img, fixed = (1, 3, 3, 32, 32), 16 + 2 * (8 + 1), {"image_sizes": torch.tensor([[16, 64]])}
    model = M(cfg).eval().requires_grad_(False)
    vlm = object.__new__(cls)
    vlm.model, vlm.image_token, inner = model, IMG, model.model
    vlm.lm = getattr(inner, "language_model", None) or inner.text_model
    vlm.encoder_layers = vlm._encoder_layers(inner)

    def sample(seed):
        g = torch.Generator().manual_seed(seed)
        ids = torch.cat([torch.randint(6, 64, (3,), generator=g), torch.tensor(around[0] + [IMG] * n_img + around[1]),
                         torch.randint(6, 64, (5,), generator=g)])[None].long()
        labels = torch.full_like(ids, -100)
        labels[0, -2:] = ids[0, -2:]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, pixel_values=torch.randn(shape, generator=g), **fixed)
    return vlm, sample
