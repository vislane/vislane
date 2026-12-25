# VisLane

Low-rank lanes for the visual tokens of vision-language models.

In a vision-language model, the tokens of an image far outnumber the words of the
question and take most of the computation of the language model. VisLane gives the
visual tokens their own, narrower versions of every attention and feed-forward block
of the language model, and leaves the original weights to the text tokens:

- a block is computed in full, through factorized projections, or through a linear
  surrogate (an affine map of low rank; at rank zero the block is skipped);
- the rank follows the *salience* of the token, a linear function fitted in closed form
  to the gradients of the model's own answers;
- one compute budget sets all ranks, over the layers and over four groups of tokens.

Nothing is trained and no labels are used: one calibration on 256 images with a prompt
serves every budget. Supported: SmolVLM-2B, LLaVA-1.5-7B, LLaVA-NeXT-7B and 13B,
Qwen2-VL-7B.

## Installation

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # any PyTorch from 2.6 on, CUDA, ROCm or CPU
python -m pytest -q                # tiny random models, about a minute on a CPU
```

## Compress a model

```bash
export HF_HOME=~/.cache/huggingface
python scripts/fetch_data.py --out data/lmudata                    # benchmark files (ScienceQA, SEED-Bench)
python scripts/fetch_calibration.py --out data/llava665k           # photographs with a prompt

C=out/calib/llava15_7b-general-s0
python scripts/calibrate.py moments  --model llava15_7b --data data --out $C --source general    # GPU, 42 GB, 4 minutes on an MI300A
python scripts/calibrate.py salience --out $C                                                     # CPU, a minute
python scripts/calibrate.py solve    --out $C                                                     # CPU, 8 minutes on 24 cores
python scripts/compress.py --model llava15_7b --calib $C --share 0.15 --run-dir out/runs/llava15-0.15
```

`--share` is the part of the visual tokens' work to keep; the last command writes the
factors to `out/runs/llava15-0.15/variant.pt`, 3.8 GB. Then, in Python:

```python
import torch
from PIL import Image

from vislane.blocks import blocks_of
from vislane.lanes import Lanes
from vislane.models import load

vlm = load("llava15_7b", device="cuda", dtype=torch.float16)
lanes = Lanes(vlm, blocks_of(vlm))
lanes.load("narrow", torch.load("out/runs/llava15-0.15/variant.pt", weights_only=True))

photo = Image.open("results/photos/coffee.png").convert("RGB")
prompt = vlm.chat("Where is the spoon? Answer the question using a single word or phrase.")
inp = vlm.to(vlm.process([prompt], [photo]))
lanes.mask = inp["input_ids"] == vlm.image_token
for name in (None, "narrow"):
    lanes.select(name)
    out = vlm.model.generate(**inp, max_new_tokens=16, do_sample=False)
    print(name, vlm.tokenizer.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True))
```

which prints

```
None ['On plate']
narrow ['On plate']
```

`lanes.mask` marks the visual tokens of the prompts about to run; `lanes.select(None)`
gives the original model back.

## What is where

| path | what |
|---|---|
| `src/vislane/moments.py` | second moments of the blocks, from random sketches of the model's own output distribution |
| `src/vislane/salience.py` | the fitted ranking of the visual tokens, and the attention rankings it is compared with |
| `src/vislane/solve.py` | the closed-form replacements: loss-aware reduced-rank regression |
| `src/vislane/budget.py` | one budget over all blocks and groups of tokens |
| `src/vislane/lanes.py` | the lanes in the running model |
| `src/vislane/cost.py` | multiply-accumulate counts |
| `src/vislane/lmms.py`, `data.py` | the prompts and metrics of lmms-eval and VLMEvalKit |
| `results/tables/` | summaries of every run of the paper; those in `runs/` are named after the hardware (`ada`: RTX 6000 Ada, `apu`: MI300A, `gpu`: V100, `cpu` and `epyc`: EPYC 9655), the model, the calibration with its seed, and the share |
| `results/published/` | the published numbers it is compared with, each file with its source |
| `paper/` | the generated tables and figures |

## The paper's tables and figures

```bash
python scripts/make_tables.py      # paper/tables/ from results/
python scripts/make_figures.py     # paper/figures/
```

| table or figure | file | from |
|---|---|---|
| where the computation goes | `figures/work.pdf` | `src/vislane/cost.py`, `results/tables/tokens.json` |
| energy found by the rankings | `figures/salience.pdf` | `results/tables/widths/` (`width_profile.py`) |
| photographs, gradient energy, salience | `figures/maps.pdf` | `results/tables/maps.json` (`salience_maps.py`) |
| score against cost | `figures/pareto.pdf` | `results/tables/runs/`, `results/published/` |
| LLaVA-1.5-7B and LLaVA-NeXT-7B on six benchmarks | `tables/visual15.tex`, `tables/visualnext.tex` | the same |
| five models beside low-rank methods | `tables/lowrank.tex` | the same; SEED-Bench by type of question: `results/tables/categories.json` (`seed_categories.py`) |
| ablations | `tables/ablation.tex` | `results/tables/fidelity/` (`fidelity.py`), `results/tables/answers/` (`answers.py`) |
| what the budget chooses | `figures/choice.pdf` | the plan in `results/tables/runs/` |
| latency and memory | `tables/latency.tex` | `bench.py` |

`tables/numbers.tex` holds every number quoted in the text.

## Rerunning the experiments

`scripts/campaign.sh` runs them all, part by part, and skips what is already there:

```bash
DATA=data HUB=$HF_HOME/hub bash scripts/campaign.sh general llava15_7b
```

On one GPU with 48 GB, a calibration takes minutes, and an evaluation on ScienceQA and
SEED-Bench (16,249 questions) from a quarter of an hour (LLaVA-1.5-7B) to almost four
hours (LLaVA-NeXT-13B, original). All parts together are roughly 50 GPU-hours.

The benchmarks of the second protocol are read from the Hugging Face cache
(`lmms-lab/GQA`, `POPE`, `MME`, `MMBench`, `ScienceQA`, `textvqa`), where `evaluate.py`
looks for them under `--hub`.

## Data and licenses

- Calibration prompts: images and first questions of the instruction mixture of
  LLaVA-1.5 (`liuhaotian/LLaVA-Instruct-150K`, CC BY 4.0), whose photographs come from
  COCO, Visual Genome and Open Images under their own terms; for the first protocol,
  ScienceQA (CC BY-NC-SA 4.0).
- Models and benchmarks are downloaded from Hugging Face under their own licenses.
- The photographs in `results/photos` are free of restrictions (see the note there).
- The code is under the MIT license.
