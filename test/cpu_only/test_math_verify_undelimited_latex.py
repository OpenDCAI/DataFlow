import pandas as pd
import pytest

from dataflow.operators.core_text.eval.bench_dataset_evaluator import BenchDatasetEvaluator
from dataflow.operators.core_text.eval.bench_dataset_evaluator_question import BenchDatasetEvaluatorQuestion
from dataflow.operators.core_text.eval.unified_bench_dataset_evaluator import UnifiedBenchDatasetEvaluator
from dataflow.operators.reasoning.filter.reasoning_answer_groundtruth_filter import ReasoningAnswerGroundTruthFilter
from dataflow.prompts.model_evaluation.general import AnswerJudgePrompt
from dataflow.utils.reasoning import math_verify_compat
from dataflow.utils.storage import DataFlowStorage


class SpyStorage(DataFlowStorage):
    def __init__(self, dataframe: pd.DataFrame):
        self.dataframe = dataframe.copy()
        self.result = None

    def get_keys_from_dataframe(self) -> list[str]:
        return self.dataframe.columns.tolist()

    def read(self, output_type="dataframe"):
        return self.dataframe.copy()

    file_name_prefix = "math-verify"

    def write(self, data):
        self.result = data.copy()
        return "memory://math-verify"


# (extracted answer, ground truth, expected match)
CASES = [
    ("\\sqrt{2}", "\\sqrt{2}", True),
    ("\\frac{\\pi}{2}", "\\frac{\\pi}{2}", True),
    ("\\frac{\\sqrt{3}}{2}", "\\frac{\\sqrt{3}}{2}", True),
    ("\\infty", "\\infty", True),
    ("[0,1)", "[0,1)", True),
    ("x^2+1", "x^2+1", True),
    ("0.5", "\\frac{1}{2}", True),
    ("1000", "1,000", True),
    ("42", "42", True),
    ("2\\sqrt{5}", "2\\sqrt{3}", False),
    ("3\\pi", "3", False),
    ("7", "8", False),
]


@pytest.mark.cpu
@pytest.mark.parametrize("answer, ground_truth, expected", CASES)
def test_math_verify_compare_reads_undelimited_latex(answer, ground_truth, expected):
    compares = [
        object.__new__(ReasoningAnswerGroundTruthFilter).math_verify_compare,
        object.__new__(BenchDatasetEvaluator).math_verify_compare,
        object.__new__(BenchDatasetEvaluatorQuestion).math_verify_compare,
        object.__new__(UnifiedBenchDatasetEvaluator)._math_verify_compare,
    ]
    for compare in compares:
        assert bool(compare(answer, ground_truth)) is expected, compare


@pytest.mark.cpu
def test_ground_truth_filter_keeps_correct_latex_answers_and_drops_wrong_ones():
    storage = SpyStorage(
        pd.DataFrame(
            [
                {"generated_cot": "So the answer is \\boxed{\\frac{\\pi}{2}}.", "golden_answer": "\\frac{\\pi}{2}"},
                {"generated_cot": "So the answer is \\boxed{\\sqrt{2}}.", "golden_answer": "\\sqrt{2}"},
                {"generated_cot": "So the answer is \\boxed{2\\sqrt{5}}.", "golden_answer": "2\\sqrt{3}"},
                {"generated_cot": "So the answer is \\boxed{3\\pi}.", "golden_answer": "3"},
            ]
        )
    )

    ReasoningAnswerGroundTruthFilter().run(storage)

    assert storage.result["golden_answer"].tolist() == ["\\frac{\\pi}{2}", "\\sqrt{2}"]


# (prediction, ground truth, expected score)
UNIFIED_QA_CASES = [
    # Math-Verify parses both and rejects; the substring hit on "3" must not win.
    ("\\boxed{3\\pi}", "3", 0.0),
    ("The answer is \\boxed{6}, not 5.", "5", 0.0),
    # Parseable and correct.
    ("So the answer is \\boxed{\\frac{1}{2}}.", "0.5", 1.0),
    ("\\boxed{2\\sqrt{3}}", "2\\sqrt{3}", 1.0),
    # Textual answers have no math verdict, so text matching still decides.
    ("He was Albert Einstein.", "Albert Einstein", 1.0),
    ("The capital is Paris.", "Paris", 1.0),
    ("The capital is Lyon.", "Paris", 0.0),
    # Different words must not match as products of symbols (a*i*p*r*s).
    ("\\boxed{Pairs}", "Paris", 0.0),
    ("\\boxed{cat}", "act", 0.0),
    # An implicit product is math, so the rejection beats the substring "3".
    ("\\boxed{3xy}", "3", 0.0),
    ("\\boxed{y+x}", "x+y", 1.0),
    ("Einstein", "Albert Einstein", 1.0),
]


@pytest.mark.cpu
def test_unified_evaluator_single_reference_math_rejection_beats_text_match(tmp_path):
    preds, golds, expected = zip(*UNIFIED_QA_CASES)
    storage = SpyStorage(pd.DataFrame({"question": ["q"] * len(preds), "target": golds, "generated_ans": preds}))

    UnifiedBenchDatasetEvaluator(
        eval_result_path=str(tmp_path / "stats.json"), eval_type="key2_qa", prompt_template=AnswerJudgePrompt()
    ).run(storage, input_question_key="question", input_target_key="target")

    assert storage.result["eval_score"].tolist() == list(expected)


@pytest.mark.cpu
def test_unified_evaluator_multi_reference_math_rejection_beats_text_match(tmp_path):
    rows = [
        ("\\boxed{3\\pi}", ["3", "4"], 0.0),
        ("\\boxed{3\\pi}", ["3", "3\\pi"], 1.0),
        ("So the answer is \\boxed{\\frac{1}{2}}.", ["2", "0.5"], 1.0),
        ("He was Albert Einstein.", ["Isaac Newton", "Albert Einstein"], 1.0),
        ("The capital is Lyon.", ["Paris", "Marseille"], 0.0),
        ("\\boxed{Pairs}", ["Paris", "Lyon"], 0.0),
        ("\\boxed{cat}", ["act", "tac"], 0.0),
        ("\\boxed{3xy}", ["3", "4"], 0.0),
        ("\\boxed{3xy}", ["3", "3yx"], 1.0),
        ("Einstein", ["Isaac Newton", "Albert Einstein"], 1.0),
    ]
    preds, targets, expected = zip(*rows)
    storage = SpyStorage(
        pd.DataFrame({"question": ["q"] * len(preds), "targets": list(targets), "generated_ans": preds})
    )

    UnifiedBenchDatasetEvaluator(
        eval_result_path=str(tmp_path / "stats.json"), eval_type="key2_q_ma", prompt_template=AnswerJudgePrompt()
    ).run(storage, input_question_key="question", input_targets_key="targets")

    assert storage.result["eval_score"].tolist() == list(expected)


@pytest.mark.cpu
@pytest.mark.parametrize("windows", [True, False])
def test_math_verify_compat_disables_timeouts_only_on_windows(monkeypatch, windows):
    calls = []
    monkeypatch.setattr(math_verify_compat, "_timeouts_broken", lambda: windows)
    monkeypatch.setattr(math_verify_compat, "_parse", lambda pred, **kw: calls.append(("parse", kw)) or [pred])
    monkeypatch.setattr(math_verify_compat, "_verify", lambda gold, target, **kw: calls.append(("verify", kw)) or True)

    math_verify_compat.verify(math_verify_compat.parse("42"), math_verify_compat.parse("42"))
    math_verify_compat.parse("42", parsing_timeout=3)

    expected = [{"parsing_timeout": None}, {"parsing_timeout": None}, {"timeout_seconds": None}] if windows else [{}, {}, {}]
    assert [kw for _, kw in calls[:3]] == expected
    assert calls[3] == ("parse", {"parsing_timeout": 3})


@pytest.mark.cpu
def test_math_verify_compat_compares_without_timeouts(monkeypatch):
    monkeypatch.setattr(math_verify_compat, "_timeouts_broken", lambda: True)

    assert math_verify_compat.verify(math_verify_compat.parse("$42$"), math_verify_compat.parse("$42$")) is True
    assert math_verify_compat.verify(math_verify_compat.parse("$7$"), math_verify_compat.parse("$8$")) is False
