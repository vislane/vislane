"""Short-answer benchmarks with the prompts and metrics of lmms-eval (LLaVA settings).

Each task yields rows {"id", "group", "question", "answer", "image"}; `question`
is the full text after the image, `image()` opens it. `score` maps the model's
texts to the benchmark's numbers.
"""

from __future__ import annotations

import glob
import io
import re
import string
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

SHORT = "\nAnswer the question using a single word or phrase."
LETTER = "\nAnswer with the option's letter from the given choices directly."


def _read(roots: list[Path], repo: str, pattern: str) -> pd.DataFrame:
    files = sorted(f for root in roots for org in ("lmms-lab-encoder", "lmms-lab")
                   for f in glob.glob(str(root / f"datasets--{org}--{repo}" / "snapshots" / "*" / pattern)))
    if not files:
        raise FileNotFoundError(f"{repo}/{pattern} under {[str(r) for r in roots]}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _image(cell):
    return lambda: Image.open(io.BytesIO(cell["bytes"])).convert("RGB")


def _present(v) -> bool:
    return v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() not in ("", "nan")


def _choices(row, letters="ABCD") -> str:
    return "\n".join(f"{c}. {row[c]}" for c in letters if c in row and _present(row[c]))


def gqa(root):
    q = _read(root, "GQA", "testdev_balanced_instructions/*.parquet")
    img = {r["id"]: r["image"] for r in _read(root, "GQA", "testdev_balanced_images/*.parquet").to_dict("records")}
    return [{"id": r["id"], "group": "", "question": r["question"] + SHORT, "answer": r["answer"],
             "image": _image(img[r["imageId"]])} for r in q.to_dict("records")]


def pope(root):
    return [{"id": str(r["id"]), "group": r["category"], "question": r["question"].strip() + SHORT, "answer": r["answer"],
             "image": _image(r["image"]), "source": r["image_source"]}
            for r in _read(root, "POPE", "data/*.parquet").to_dict("records")]


def mme(root):
    rows = []
    for i, r in enumerate(_read(root, "MME", "data/*.parquet").to_dict("records")):
        q = r["question"].strip().replace(" Please answer yes or no.", "")
        rows.append({"id": f"{r['question_id']}#{i}", "group": f"{r['category']}|{r['question_id']}", "question": q + SHORT,
                     "answer": r["answer"], "image": _image(r["image"])})
    return rows


def mmbench(root):
    rows = []
    for r in _read(root, "MMBench", "en/dev*.parquet").to_dict("records"):
        q = f"{r['hint']}\n{r['question']}" if _present(r["hint"]) else r["question"]
        rows.append({"id": str(r["index"]), "group": r["category"], "question": f"{q}\n{_choices(r)}{LETTER}",
                     "answer": r["answer"], "image": _image(r["image"]),
                     "choices": {c: str(r[c]) for c in "ABCD" if _present(r[c])}})
    return rows


def scienceqa(root):
    rows = []
    for i, r in enumerate(_read(root, "ScienceQA", "ScienceQA-IMG/test*.parquet").to_dict("records")):
        q = f"Context: {r['hint']}\n{r['question']}" if _present(r["hint"]) else r["question"]
        opts = "\n".join(f"{string.ascii_uppercase[k]}. {c}" for k, c in enumerate(r["choices"]))
        rows.append({"id": str(i), "group": r["subject"], "question": f"{q}\n{opts}{LETTER}",
                     "answer": string.ascii_uppercase[int(r["answer"])], "image": _image(r["image"])})
    return rows


def textvqa(root):
    """Validation split with the reference OCR tokens in the prompt, as in LLaVA's evaluation."""
    rows = []
    for r in _read(root, "textvqa", "data/validation*.parquet").to_dict("records"):
        ocr = ", ".join(r["ocr_tokens"])
        rows.append({"id": str(r["question_id"]), "group": "", "question": f"{r['question'].capitalize()}"
                     f"\nReference OCR token: {ocr}{SHORT}", "answer": list(r["answers"]), "image": _image(r["image"])})
    return rows


def seed(tsv):
    """The image part of SEED-Bench, from VLMEvalKit's file, with LLaVA's prompt."""
    from . import data
    return [{"id": str(r["index"]), "group": r["category"], "question": f"{r['question']}\n{_choices(r)}{LETTER}",
             "answer": r["answer"], "image": (lambda s=r["image"]: data.decode_image(s))}
            for r in data.load_benchmark(tsv).to_dict("records")]


def _plain(t: str) -> str:
    return re.sub(rf"[{re.escape(string.punctuation)}]", "", t.strip().lower()).strip()


# VQA's official answer normalization (Antol et al., 2015)
_NUMBER = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())} | {"none": "0"}
_CONTRACTIONS = {w.replace("'", ""): w for w in (
    "ain't aren't can't could've couldn't couldn't've didn't doesn't don't hadn't hasn't haven't he'd he'd've he's how'd "
    "how'll how's i'd've i'm i've isn't it'd it'd've it'll let's ma'am mightn't might've mustn't must've needn't not've "
    "o'clock oughtn't shan't she'd've should've shouldn't somebody'd somebody'll somebody's someone'd someone'll someone's "
    "something'd something'll that'd that'd've that's there'd there'd've there're there's they'd they'd've they'll they're "
    "they've 'twas wasn't we'd've we've weren't what'll what're what's what've when's where'd where's where've who'd "
    "who'd've who'll who's who've why'll why're why's won't would've wouldn't y'all you'd you'd've you'll you're you've").split()}
_PUNCT = ";/[]\"{}()=+\\_-><@`,?!"


def _vqa(t: str) -> str:
    t = t.replace("\n", " ").replace("\t", " ").strip().lower()
    comma = re.search(r"(\d)(\,)(\d)", t) is not None
    for c in _PUNCT:
        t = t.replace(c, "") if (c + " " in t or " " + c in t) or comma else t.replace(c, " ")
    t = re.sub(r"(?!<=\d)(\.)(?!\d)", "", t)
    words = [_NUMBER.get(w, w) for w in t.split()]
    return " ".join(_CONTRACTIONS.get(w, w) for w in words if w not in ("a", "an", "the"))


def _vqa_accuracy(text: str, answers: list[str]) -> float:
    """Mean over the ten annotators of min(1, matches among the other nine / 3)."""
    p, gt = _vqa(text), [_vqa(a) for a in answers]
    return sum(min(1.0, sum(gt[j] == p for j in range(len(gt)) if j != i) / 3) for i in range(len(gt))) / len(gt)


def _letter(text: str) -> str:
    """lmms-eval's rule for LLaVA's choice benchmarks: the first letter of the answer."""
    m = re.match(r"\s*\(?([A-Z])\b", text)
    return m.group(1) if m else ""


def _hit(task: str, row: dict, text: str) -> float:
    if task == "textvqa":
        return _vqa_accuracy(text, row["answer"])
    if task == "gqa":
        return int(_plain(text) == _plain(row["answer"]))
    if task in ("pope", "mme"):
        w = _plain(text).split()
        return int(bool(w) and w[0] == row["answer"].lower())
    return int(_letter(text) == row["answer"])


def score(task: str, rows: list[dict], texts: list[str]) -> dict:
    hits = [_hit(task, r, t) for r, t in zip(rows, texts)]
    out = {"questions": len(rows), "accuracy": 100 * sum(hits) / len(rows)}
    if task == "mmbench":                                   # circular: every rotation of a question must be right
        base = defaultdict(list)
        for r, h in zip(rows, hits):
            base[int(r["id"]) % 10 ** 6].append(h)
        out["per_row"], out["accuracy"] = out["accuracy"], 100 * sum(all(v) for v in base.values()) / len(base)
    if task == "pope":
        yes = [bool(_plain(t).split()) and _plain(t).split()[0] == "yes" for t in texts]
        tp = sum(y and r["answer"] == "yes" for y, r in zip(yes, rows))
        out["f1"] = 100 * 2 * tp / max(1, sum(yes) + sum(r["answer"] == "yes" for r in rows))
    if task == "mme":                                       # accuracy per question plus accuracy per image, per category
        per = defaultdict(lambda: defaultdict(list))
        for r, h in zip(rows, hits):
            cat, img = r["group"].split("|", 1)
            per[cat][img].append(h)
        cat = {c: 100 * (sum(map(sum, v.values())) / sum(map(len, v.values())) + sum(all(x) for x in v.values()) / len(v))
               for c, v in per.items()}
        cognition = ("code_reasoning", "numerical_calculation", "text_translation", "commonsense_reasoning")
        out["cognition"] = sum(cat[c] for c in cognition if c in cat)
        out["perception"] = sum(v for c, v in cat.items() if c not in cognition)
        out["total"] = out["cognition"] + out["perception"]
    return out


TASKS = {"textvqa": textvqa, "gqa": gqa, "pope": pope, "mme": mme, "mmbench": mmbench, "scienceqa": scienceqa}


def load_task(task: str, hubs: list[str | Path], lmudata: str | Path) -> list[dict]:
    """hubs: Hugging Face hub directories to search for the lmms-eval datasets."""
    if task == "seed":
        return seed(Path(lmudata) / "SEEDBench_IMG.tsv")
    return TASKS[task]([Path(h) for h in hubs])
