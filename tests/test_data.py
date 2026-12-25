from vislane import data, lmms
from vislane.models import Qwen2VL


def test_calibration_question_as_benchmark_line():
    line = data.as_line({"question": "Which one?\nContext: Look (closely).\nOptions: (A) red (dark) fox (B) hen (C) cat"})
    assert line == {"question": "Which one?", "hint": "Look (closely).", "A": "red (dark) fox", "B": "hen", "C": "cat"}
    assert data.native_prompt(line).startswith("Hint: Look (closely).\nQuestion: Which one?\nOptions:\nA. red (dark) fox\n")
    assert "hint" not in data.as_line({"question": "Q?\nContext: N/A\nOptions: (A) x (B) y"})


def test_choice_matching():
    c = {"A": "red fox", "B": "hen"}
    assert [data.infer_choice(t, c) for t in ("A", "The answer is B.", "It is the hen", "A or B")] == ["A", "B", "B", None]


def test_qwen2vl_prompts_and_matching():
    """As LSVD's two evaluators: 'Answer: X' on ScienceQA, the text of a direct answer on SEED-Bench."""
    line = {"question": "What is this?", "A": "A river", "B": "Taking a picture", "C": "A dog"}
    ask = {b: Qwen2VL.question(None, line, b).split("options above. \n")[1] for b in ("ScienceQA_TEST", "SEEDBench_IMG")}
    assert ask["ScienceQA_TEST"].endswith("'Answer: $LETTER' (without quotes), where LETTER is one of A, B, C, or D.")
    assert ask["SEEDBench_IMG"] == "Answer the question directly. Put only the final answer in the last line."
    match = lambda text, b: data.infer_choice(Qwen2VL.parse(None, text, b), data.options(line))
    assert [match(t, "ScienceQA_TEST") for t in ("Answer: B", "A dog runs.\nAnswer: C", "(B)", "The option is A.")] == ["B", "C", "B", "A"]
    assert [match(t, "SEEDBench_IMG") for t in ("B. Taking a picture", "Answer: C. A dog", "C.", "A river")] == ["B", "C", "C", "A"]


def test_scores():
    rows = [dict(id=str(i), group=f"existence|{i // 2}", answer=a) for i, a in enumerate(["Yes", "No", "Yes", "No"])]
    assert lmms.score("mme", rows, ["Yes", "No", "yes.", "Yes"])["perception"] == 125.0
    assert lmms.score("pope", [dict(group="", answer=a) for a in ("yes", "no", "yes")], ["Yes", "yes", "No"])["f1"] == 50.0
    circular = lmms.score("mmbench", [dict(id=str(i), answer="A", group="") for i in (5, 1000005, 7)], ["A", "B", "A"])
    assert circular["accuracy"] == 50.0
    assert lmms._vqa("The 10,000 dogs dont run.") == "10000 dogs don't run"
    assert abs(lmms._vqa_accuracy("nokia", ["nokia"] * 2 + ["x"] * 8) - 0.6) < 1e-12
