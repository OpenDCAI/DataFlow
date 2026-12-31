"""Rows that nobody could grade must not count as wrong answers."""

import json

import pandas as pd
import pytest

pytestmark = pytest.mark.cpu

RIGHT = '{"judgement_result": true}'
WRONG = '{"judgement_result": false}'


class InMemoryStorage:
    """Minimal DataFlowStorage stand-in so operators can run without disk I/O."""

    file_name_prefix = "skipped_references"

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


def evaluate(operator_name, references, replies, path, **options):
    """The saved statistics and the match column of one semantic evaluation."""
    from dataflow.operators import core_text
    from dataflow.prompts.model_evaluation import general

    with_question = operator_name == "BenchDatasetEvaluatorQuestion"
    if options.get("support_subquestions"):
        prompt = general.AnswerJudgeMultipleQuestionsPrompt()
    elif with_question:
        prompt = general.AnswerJudgePromptQuestion()
    else:
        prompt = general.AnswerJudgePrompt()
    operator = getattr(core_text, operator_name)(
        eval_result_path=str(path),
        compare_method="semantic",
        llm_serving=FixedJudge(replies),
        prompt_template=prompt,
        **options,
    )
    storage = InMemoryStorage(
        pd.DataFrame(
            {
                "question": "q",
                "generated_cot": "a",
                "golden_answer": references,
            }
        )
    )
    operator.run(
        storage=storage,
        **({"input_question_key": "question"} if with_question else {}),
    )
    statistics = json.loads(path.read_text())[0]
    return operator, statistics, storage.dataframe["answer_match_result"].tolist()


both_operators = pytest.mark.parametrize(
    "operator_name", ["BenchDatasetEvaluator", "BenchDatasetEvaluatorQuestion"]
)


@both_operators
def test_rows_without_a_reference_leave_the_accuracy(operator_name, tmp_path):
    references = ["r", "", "r", None, "r", "r"]
    replies = [RIGHT, RIGHT, WRONG, RIGHT]
    _, statistics, matches = evaluate(
        operator_name, references, replies, tmp_path / "result.json"
    )
    assert statistics["accuracy"] == 0.75
    assert statistics["total_samples"] == 6
    assert statistics["valid_samples"] == 4
    assert statistics["matched_samples"] == 3
    assert statistics["skipped_count"] == 2
    # The output rows are as before.
    assert matches == [True, False, True, False, False, True]


@both_operators
def test_a_complete_file_keeps_its_accuracy(operator_name, tmp_path):
    _, statistics, _ = evaluate(
        operator_name, ["r"] * 4, [RIGHT, WRONG, WRONG, WRONG], tmp_path / "result.json"
    )
    assert statistics["accuracy"] == 0.25
    assert statistics["valid_samples"] == 4
    assert statistics["skipped_count"] == 0


@both_operators
def test_empty_replies_and_skipped_rows_are_counted_apart(operator_name, tmp_path):
    _, statistics, _ = evaluate(
        operator_name, ["r", "r", "r", ""], [RIGHT, WRONG, ""], tmp_path / "result.json"
    )
    assert statistics["accuracy"] == 0.5
    assert statistics["valid_samples"] == 2
    assert statistics["empty_responses_count"] == 1
    assert statistics["skipped_count"] == 1


@both_operators
def test_a_second_run_starts_from_zero(operator_name, tmp_path):
    path = tmp_path / "result.json"
    operator, first, _ = evaluate(operator_name, ["r", ""], [RIGHT], path)
    assert first["skipped_count"] == 1

    operator.llm_serving = FixedJudge([RIGHT, WRONG])
    storage = InMemoryStorage(
        pd.DataFrame({"question": "q", "generated_cot": "a", "golden_answer": ["r", "r"]})
    )
    if operator_name == "BenchDatasetEvaluatorQuestion":
        operator.run(storage=storage, input_question_key="question")
    else:
        operator.run(storage=storage)
    second = json.loads(path.read_text())[0]
    assert (second["accuracy"], second["skipped_count"]) == (0.5, 0)


def test_a_row_whose_sub_questions_are_all_empty_is_skipped(tmp_path):
    """The prompt tells the judge to answer "empty" when the reference lacks a part."""
    replies = [
        '{"judgement": ["true", "true"]}',
        '{"judgement": ["true", "false"]}',
        '{"judgement": ["true", "empty"]}',
        '{"judgement": ["empty", "empty"]}',
        "not json",
    ]
    _, statistics, matches = evaluate(
        "BenchDatasetEvaluatorQuestion",
        ["r"] * 5 + [""],
        replies,
        tmp_path / "result.json",
        support_subquestions=True,
    )
    assert matches == [True, False, True, False, False, False]
    assert statistics["valid_samples"] == 3
    assert statistics["accuracy"] == pytest.approx(2 / 3)
    assert statistics["empty_responses_count"] == 1
    assert statistics["skipped_count"] == 2
    assert statistics["total_subquestions"] == 5
    assert statistics["subquestion_accuracy"] == 0.8
