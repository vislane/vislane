"""The comparison that drops tokens, the evaluation and the agreement script, on a tiny model."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from tiny import IMG, tiny

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import answers  # noqa: E402
import evaluate  # noqa: E402
from evaluate import Dropped, answer  # noqa: E402


class Words:
    pad_token_id, eos_token_id = 0, 0

    @staticmethod
    def batch_decode(out, skip_special_tokens):
        return [r.tolist() for r in out]


def test_dropping_tokens():
    vlm, sample = tiny("llava")
    vlm.device, vlm.tokenizer = torch.device("cpu"), Words()
    inp = {k: torch.cat([sample(1)[k], sample(2)[k]]) for k in ("input_ids", "attention_mask", "pixel_values")}
    w, seen = torch.randn(24, generator=torch.Generator().manual_seed(0)), []
    h = vlm.lm.register_forward_pre_hook(lambda _, a, k: seen.append(k["inputs_embeds"]), with_kwargs=True)
    with torch.no_grad():
        vlm.model(**inp)
    h.remove()
    got = Dropped(vlm, {"keep": 5, "salience": w}).inputs(inp)
    for row in range(2):
        marked = inp["input_ids"][row] == IMG
        score = seen[0][row] @ w
        cut = score[marked].sort(descending=True).values[4]
        want = seen[0][row][~marked | (score >= cut)]
        assert torch.equal(got["inputs_embeds"][row], want) and len(want) == 8 + 5
    everything = answer(vlm, Dropped(vlm, {"keep": 16, "salience": w}), inp, 4)      # nothing dropped: the model's own answers
    assert everything == answer(vlm, None, inp, 4)
    assert SimpleNamespace(**got).attention_mask.shape == (2, 13)


def test_evaluation_goes_on_where_it_stopped(tmp_path, monkeypatch):
    calls = []

    class Task:
        def __init__(self, vlm, name, args):
            self.name, self.ids = name, [f"{name}{i}" for i in range(5)]

        def inputs(self, vlm, i):
            calls.append(self.ids[i])
            return {k: v for k, v in sample(i).items() if k != "labels"}

        def record(self, i, text):
            return {"hit": 1}

        def summary(self, rec):
            return {"questions": len(rec), "accuracy": 100.0}

    vlm, sample = tiny("llava")
    vlm.device, vlm.tokenizer, vlm.max_new_tokens = torch.device("cpu"), Words(), 2
    vlm.to, vlm.processor = lambda x: x, SimpleNamespace(tokenizer=Words())
    monkeypatch.setattr(evaluate, "load", lambda *a, **k: vlm)
    monkeypatch.setattr(evaluate, "Short", Task)
    base = ["evaluate.py", "--model", "tiny", "--run-dir", str(tmp_path), "--data", "d", "--batch", "2", "--benchmark"]
    monkeypatch.setattr(sys, "argv", [*base, "gqa", "pope"])
    evaluate.main()
    assert sorted(calls) == [f"{n}{i}" for n in ("gqa", "pope") for i in range(5)]
    assert json.loads((tmp_path / "pope.json").read_text()) == {"benchmark": "pope", "questions": 5, "accuracy": 100.0}
    lines = (tmp_path / "gqa.0of1.jsonl").read_text().splitlines()
    (tmp_path / "gqa.0of1.jsonl").write_text("\n".join(lines[:3]) + "\n" + lines[3][:9])        # killed while it wrote the fourth answer
    calls.clear()
    monkeypatch.setattr(sys, "argv", [*base, "gqa"])
    evaluate.main()
    assert len(calls) == 2 and len(evaluate.read(tmp_path / "gqa.0of1.jsonl")) == 5


class Scaled:
    """Stands for the variants: "0.5" halves the last norm of the language model."""

    def __init__(self, vlm, args):
        self.info, self.lm = {s: {} for s in args.variants}, SimpleNamespace(mask=None)
        self.weight = vlm.lm.norm.weight
        self.whole = self.weight.data.clone()

    def select(self, spec):
        self.weight.data.copy_(self.whole * float(spec or 1))


def test_agreement_goes_on_where_it_stopped(tmp_path, monkeypatch):
    def load(*a, **k):
        vlm, sample = tiny("llava")
        vlm.respond = lambda question, image, n: (sample(int(question)), 3)
        return vlm

    monkeypatch.setattr(answers, "load", load)
    monkeypatch.setattr(answers, "Variants", Scaled)
    monkeypatch.setattr(answers, "prompts", lambda task, args: [(f"q{i}", str(i), lambda: None) for i in range(args.questions)])

    def run(name, questions):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["answers.py", "--model", "tiny", "--calib", "c", "--data", "d", "--hub", "h", "--out", str(out),
                                          "--tasks", "gqa", "pope", "--variants", "1", "0.5", "--questions", str(questions)])
        answers.main()
        return json.loads(out.read_text())["tasks"]

    whole = run("whole.json", 4)
    assert len(run("parts.json", 2)["gqa"]) == 2
    assert run("parts.json", 4) == whole and [r["id"] for r in whole["pope"]] == ["q0", "q1", "q2", "q3"]
    vlm, sample = tiny("llava")
    half = Scaled(vlm, SimpleNamespace(variants=[]))
    for i, r in enumerate(whole["gqa"]):
        with torch.no_grad():
            half.select(None)
            ref = vlm.model(**sample(i)).logits[0, -3:].log_softmax(-1)
            half.select("0.5")
            q = vlm.model(**sample(i)).logits[0, -3:].log_softmax(-1)
        assert r["1"] == [[0.0] * 3, [1] * 3]                         # the reused features give the model's own logits
        assert torch.allclose(torch.tensor(r["0.5"][0]), (ref.exp() * (ref - q)).sum(-1), atol=2e-6) and min(r["0.5"][0]) > 1e-5
        assert r["0.5"][1] == (ref.argmax(-1) == q.argmax(-1)).int().tolist()


def test_seed_categories(tmp_path):
    """Hits are counted per type of question, over the shards of a run; a run that lacks an answer is left out."""
    (tmp_path / "s.tsv").write_text("index\tquestion\tcategory\n1\ta\tCounting\n2\tb\tScene\n3\tc\tScene\n")
    for run, answers in (("full", (("0of2", [("1", 0), ("3", 1)]), ("1of2", [("2", 1)]))), ("partial", (("0of1", [("1", 1), ("2", 1)]),))):
        (tmp_path / "runs" / run).mkdir(parents=True)
        for shard, rows in answers:
            (tmp_path / "runs" / run / f"SEEDBench_IMG.{shard}.jsonl").write_text("".join(json.dumps({"index": i, "hit": h}) + "\n" for i, h in rows))
    out = tmp_path / "c.json"
    subprocess.run([sys.executable, str(Path(evaluate.__file__).with_name("seed_categories.py")), "--tsv", str(tmp_path / "s.tsv"), "--out", str(out), str(tmp_path / "runs")], check=True)
    assert json.loads(out.read_text()) == {"full": {"Scene": [2, 2], "Counting": [1, 0]}}
