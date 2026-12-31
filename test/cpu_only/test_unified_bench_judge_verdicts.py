"""Only a clear verdict from the judge may change the accuracy."""

import json

import pandas as pd
import pytest

pytestmark = pytest.mark.cpu

RIGHT = '{"judgement_result": true}'
WRONG = '{"judgement_result": false}'


class InMemoryStorage:
    """Minimal DataFlowStorage stand-in so the operator can run without disk I/O."""

    file_name_prefix = "judge_verdicts"

    def __init__(self, dataframe: pd.DataFrame):
        self.dataframe = dataframe

    def read(self, _output_type: str) -> pd.DataFrame:
        return self.dataframe

    def write(self, dataframe: pd.DataFrame) -> str:
        self.dataframe = dataframe
        return "in_memory.json"


class FixedJudge:
    """Returns the given replies, one per question it is asked."""

    def __init__(self, replies):
        self.replies = replies

    def generate_from_input(self, user_inputs, system_prompt):
        assert len(user_inputs) == len(self.replies)
        return self.replies


def evaluate(replies, path):
    """The saved statistics and the graded rows of one semantic evaluation."""
    from dataflow.operators.core_text import UnifiedBenchDatasetEvaluator

    operator = UnifiedBenchDatasetEvaluator(
        eval_result_path=str(path),
        eval_type="key2_qa",
        llm_serving=FixedJudge(replies),
        prompt_template=None,
        use_semantic_judge=True,
    )
    storage = InMemoryStorage(
        pd.DataFrame({"question": "q", "target": "a", "generated_ans": ["b"] * len(replies)})
    )
    operator.run(storage=storage, input_question_key="question", input_target_key="target")
    return json.loads(path.read_text())[0], storage.dataframe


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        (RIGHT, 1.0),
        (WRONG, 0.0),
        ('{"judgement_result": "true"}', 1.0),
        ('{"judgement_result": "false"}', 0.0),
        ('{"judgement_result": "False"}', 0.0),
        ("{'judgement_result': True}", 1.0),
        ('```json\n{"judgement_result": "false"}\n```', 0.0),
        ('It is true that both name Paris.\n{"judgement_result": false}', 0.0),
        ("True", 1.0),
        ("false.", 0.0),
    ],
)
def test_a_clear_verdict_is_read_as_given(reply, score, tmp_path):
    statistics, rows = evaluate([reply], tmp_path / "result.json")

    assert rows["eval_score"].tolist() == [score]
    assert rows["eval_valid"].tolist() == [True]
    assert rows["eval_error"].tolist() == [""]
    assert (statistics["valid_samples"], statistics["accuracy"]) == (1, score)


@pytest.mark.parametrize(
    "reply",
    [
        None,  # The serving returns None once its retries are used up.
        "  ",
        "I cannot evaluate this answer.",
        "The claim is untrue.",
        "It could be true or false.",
        '{"judgement_result": null, "reason": "true to the text"}',
        RIGHT + WRONG,
    ],
)
def test_a_reply_without_a_clear_verdict_leaves_the_accuracy(reply, tmp_path):
    statistics, rows = evaluate([RIGHT, reply, WRONG], tmp_path / "result.json")

    assert rows["eval_valid"].tolist() == [True, False, True]
    assert rows["eval_error"].tolist() == ["", "semantic_judge_no_verdict", ""]
    assert pd.isna(rows["eval_score"][1])
    assert (statistics["total_samples"], statistics["valid_samples"]) == (3, 2)
    assert statistics["accuracy"] == 0.5


def test_ten_questions_with_two_lost_replies(tmp_path):
    replies = [RIGHT] * 6 + ['{"judgement_result": "false"}'] * 2 + [None, "Error: overloaded"]

    statistics, _ = evaluate(replies, tmp_path / "result.json")

    assert (statistics["total_samples"], statistics["valid_samples"]) == (10, 8)
    assert statistics["accuracy"] == 0.75
