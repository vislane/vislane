"""One interface over the vision-language models: inputs, layers, image tokens.

`prompt` and `parse` follow LSVD's released evaluators (Apache-2.0,
github.com/SAI-Lab-NYU/LSVD), so that accuracies stand beside the published ones;
`chat` is each model's own conversation template.
"""

from __future__ import annotations

import re

import torch
from PIL import Image

from . import data


HF_ID = {
    "smolvlm": "HuggingFaceTB/SmolVLM-Instruct",
    "llava15_7b": "llava-hf/llava-1.5-7b-hf",
    "llavanext_7b": "llava-hf/llava-v1.6-vicuna-7b-hf",
    "llavanext_13b": "llava-hf/llava-v1.6-vicuna-13b-hf",
    "qwen2vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
}


class _Entry(Exception):
    """Carries a prompt out of the forward pass."""


class VLM:
    """Base class; prompts, templates and answer parsing differ per family."""

    max_new_tokens = 16
    lead = ""                              # text that brings the option letter to the next position
    class_tokens = 0                       # tokens before the patches in the vision encoder

    def __init__(self, name: str, dtype=torch.float32, device: str = "cpu"):
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.name, self.device, self.dtype = name, torch.device(device), dtype
        self.processor = AutoProcessor.from_pretrained(HF_ID[name])
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForVision2Seq.from_pretrained(
            HF_ID[name], torch_dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
        ).to(self.device).eval().requires_grad_(False)
        inner = self.model.model
        self.lm = getattr(inner, "language_model", None) or inner.text_model
        self.head = self.model.lm_head
        self.encoder_layers = self._encoder_layers(inner)
        cfg = self.model.config
        self.image_token = getattr(cfg, "image_token_id", None) or cfg.image_token_index

    # per family

    def _encoder_layers(self, inner) -> list:
        """The vision encoder's layers whose output reaches the language model."""
        raise NotImplementedError

    def token_scores(self, patches: torch.Tensor) -> torch.Tensor | None:
        """Scores of the language model's visual tokens, in order, from those of the encoder's patches (tiles, patches)."""
        return patches.reshape(-1)

    def follow_patches(self, scores):
        """For models that rearrange the patches after the projector. Returns what undoes it."""
        return lambda: None

    def prompt(self, question: str) -> str:
        """The text of a conversation that ends where the answer begins."""
        raise NotImplementedError

    def chat(self, text: str) -> str:
        """One turn about the image in the model's own template (lmms-eval's protocol)."""
        return self.prompt(text)

    def question(self, line, benchmark: str) -> str:
        return data.native_prompt(line)

    def answer_text(self, answer: str) -> str:
        """The answer as it continues `prompt`."""
        return answer

    def parse(self, text: str, benchmark: str) -> str:
        """The part of an answer that is matched with the options."""
        return text.strip()

    def process(self, texts: list[str], images: list[Image.Image]) -> dict:
        return dict(self.processor(text=texts, images=[[i] for i in images], return_tensors="pt", padding=True))

    # shared

    def to(self, inputs: dict) -> dict:
        return {k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
                for k, v in inputs.items() if torch.is_tensor(v)}

    def embed(self, inputs: dict) -> torch.Tensor:
        """The prompts as they enter the language model, (rows, tokens, hidden size)."""
        def stop(_, args, kwargs):
            raise _Entry(kwargs["inputs_embeds"])
        hook = self.lm.register_forward_pre_hook(stop, with_kwargs=True)
        try:
            self.model.model(**inputs, use_cache=False)
        except _Entry as e:
            return e.args[0]
        finally:
            hook.remove()

    def calib_inputs(self, row: dict) -> dict:
        img = Image.open(row["image"]).convert("RGB")
        text = self.prompt(row["question"])
        full = self.process([text + self.answer_text(row["answer"])], [img])
        n_q = self.process([text], [img])["input_ids"].shape[1]
        labels = full["input_ids"].clone()
        labels[:, :n_q] = -100
        return self.to(full) | {"labels": labels.to(self.device)}

    def prompt_inputs(self, row: dict, benchmark: str = "ScienceQA_TEST") -> dict:
        """A calibration question in the benchmark's prompt, without an answer."""
        text = self.prompt(self.question(data.as_line(row), benchmark))
        return self.to(self.process([text], [Image.open(row["image"]).convert("RGB")]))

    @torch.no_grad()
    def respond(self, prompt: str, image: Image.Image, max_new: int) -> tuple[dict, int]:
        """The prompt followed by the model's own greedy answer, but for its last token.

        Returns the inputs and the number k of answer tokens: the logits of the
        last k positions are those the answer was read from.
        """
        inp = self.to(self.process([self.chat(prompt)], [image]))
        n = inp["input_ids"].shape[1]
        out = self.model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=max_new,
                                  pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        k = out.shape[1] - n
        more = out[:, n:-1]
        return inp | {"input_ids": out[:, :-1],
                      "attention_mask": torch.cat([inp["attention_mask"], torch.ones_like(more)], 1)}, k

    def eval_inputs(self, lines: list, benchmark: str) -> dict:
        return self.to(self.process([self.prompt(self.question(x, benchmark)) for x in lines],
                                    [data.decode_image(x["image"]) for x in lines]))


class SmolVLM(VLM):
    def _encoder_layers(self, inner):
        return list(inner.vision_model.encoder.layers)

    def token_scores(self, patches):
        c = self.model.model.connector                               # merges squares of patches into tokens
        return c.pixel_shuffle(patches[..., None], c.scale_factor).mean(-1).reshape(-1)

    def chat(self, text):
        return f"<|im_start|>User:<image>{text}<end_of_utterance>\nAssistant:"

    def prompt(self, question):
        text = question.strip()
        for k, v in {"\nOptions:": "\nChoices:",
                     "Please select the correct answer from the options above.": "Answer with the letter."}.items():
            text = text.replace(k, v)
        return f"<|im_start|>User:<image>{text}<end_of_utterance>\nAssistant: Answer:"


def vicuna_chat(text: str) -> str:
    """One turn about the image in the conversation template that LLaVA and lmms-eval use with Vicuna."""
    return ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and "
            f"polite answers to the user's questions. USER: <image>\n{text} ASSISTANT:")


def clip_layers(vlm, inner) -> list:
    """LLaVA reads the features before the last layer: the layers after them never run for the answer."""
    keep = vlm.model.config.vision_feature_layer
    layers = list(inner.vision_tower.vision_model.encoder.layers)
    return layers[: len(layers) + 1 + keep] if keep < 0 else layers[:keep]


class Llava15(VLM):
    """LLaVA-1.5: LLaVA's own tokenization around the image and its square padding."""

    _encoder_layers = clip_layers
    class_tokens = 1

    SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the human's questions. ")
    N_IMAGE = 576

    def question(self, line, benchmark):
        return data.llava_prompt(line)

    def prompt(self, question):
        return f"{self.SYSTEM}USER:  <image> {question} ASSISTANT: "

    def chat(self, text):
        return vicuna_chat(text)

    @staticmethod
    def pad_square(img: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        out = Image.new("RGB", (side, side), fill)
        out.paste(img, ((side - w) // 2, (side - h) // 2))
        return out

    def ids(self, text: str) -> list[int]:
        before, after = text.split("<image>")
        tail = self.tokenizer(after).input_ids
        return self.tokenizer(before).input_ids + [self.image_token] * self.N_IMAGE + tail[1:]

    def process(self, texts, images):
        ip = self.processor.image_processor
        fill = tuple(int(x * 255) for x in ip.image_mean)
        pix = ip([self.pad_square(i, fill) for i in images], return_tensors="pt")["pixel_values"]
        rows = [self.ids(t) for t in texts]
        n = max(map(len, rows))
        pad = self.tokenizer.pad_token_id
        return {"input_ids": torch.tensor([[pad] * (n - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows]),
                "pixel_values": pix}


class LlavaNext(VLM):
    _encoder_layers = clip_layers
    class_tokens = 1

    def token_scores(self, patches):
        return None                                                  # known once the tiles are packed

    def follow_patches(self, scores):
        """The packing drops padding and adds a separator after every row: send the scores the same way.

        The separators are no patches; they are few and rank first.
        """
        inner = self.model.model
        pack = inner.pack_image_features

        def packed(image_features, image_sizes, *args, image_newline=None, **kwargs):
            tiles = [f.shape[0] for f in image_features]
            top = 2 * scores.raw.max()
            s, _ = pack([x[..., None] for x in scores.raw.split(tiles)], image_sizes, *args,
                        image_newline=None if image_newline is None else top[None], **kwargs)
            scores.values = s[:, 0]
            return pack(image_features, image_sizes, *args, image_newline=image_newline, **kwargs)
        inner.pack_image_features = packed
        return lambda: setattr(inner, "pack_image_features", pack)

    def question(self, line, benchmark):
        return data.llava_prompt(line)

    def prompt(self, question):
        turn = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return self.processor.apply_chat_template(turn, add_generation_prompt=True)

    def chat(self, text):
        return vicuna_chat(text)

    def answer_text(self, answer):
        return " " + answer

    def process(self, texts, images):
        return dict(self.processor(text=texts, images=images, return_tensors="pt", padding=True))


class Qwen2VL(VLM):
    """Qwen2-VL: at least 1,280 image tokens.

    LSVD's evaluators ask for 'Answer: X' on ScienceQA. SEED-Bench's file has no column with the type of the question, so
    that they ask for a direct answer there, and match its text.
    """

    max_new_tokens = 512
    lead = "Answer:"

    def _encoder_layers(self, inner):
        return list(inner.visual.blocks)

    def token_scores(self, patches):
        n = self.model.config.vision_config.spatial_merge_size ** 2  # patches of a token follow each other
        return patches.view(-1, n).mean(1)

    PIXELS = {"min_pixels": 1280 * 28 * 28, "max_pixels": 16384 * 28 * 28}

    def question(self, line, benchmark):
        if benchmark != "ScienceQA_TEST":
            return data.native_prompt(line) + "Answer the question directly. Put only the final answer in the last line."
        return (data.native_prompt(line) + "Answer the following multiple-choice question. The last line of your response should be "
                "exactly: 'Answer: $LETTER' (without quotes), where LETTER is one of A, B, C, or D.")

    def prompt(self, question):
        turn = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return self.processor.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)

    def process(self, texts, images):
        from qwen_vl_utils import process_vision_info
        msgs = [[{"role": "user", "content": [{"type": "image", "image": i} | self.PIXELS]}] for i in images]
        imgs, _ = process_vision_info(msgs)
        return dict(self.processor(text=texts, images=imgs, return_tensors="pt", padding=True))

    def parse(self, text, benchmark):
        txt = re.sub(r"\s+", " ", re.sub(r"<\|[^|]+?\|>", " ", text)).strip()
        if benchmark != "ScienceQA_TEST":
            tagged = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, re.I)
            return tagged[1] if tagged else re.sub(r"^answer\s*[:：]\s*", "", txt, flags=re.I)
        for pat in (r"ANSWER\s*(?:IS|:|：)?\s*\(?([A-D])\)?\b", r"OPTION\s*(?:IS|:|：)?\s*\(?([A-D])\)?\b",
                    r"CHOICE\s*(?:IS|:|：)?\s*\(?([A-D])\)?\b", r"^\s*\(?([A-D])\)?\s*$",
                    r"(?<![A-Z])([A-D])(?![A-Z])"):
            hits = re.findall(pat, txt.upper())
            if hits:
                return hits[-1]
        return txt


FAMILY = {"smolvlm": SmolVLM, "llava15_7b": Llava15, "llavanext_7b": LlavaNext,
          "llavanext_13b": LlavaNext, "qwen2vl_7b": Qwen2VL}


def load(name: str, dtype=torch.float32, device: str = "cpu") -> VLM:
    return FAMILY[name](name, dtype, device)
