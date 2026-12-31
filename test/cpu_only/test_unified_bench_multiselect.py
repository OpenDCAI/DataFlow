import json
from unittest.mock import Mock

import pandas as pd
import pytest

from dataflow.operators.core_text.eval.unified_bench_dataset_evaluator import (
    UnifiedBenchDatasetEvaluator,
)

pytestmark = pytest.mark.cpu


def _evaluate(tmp_path, labels, predictions):
    storage = Mock(file_name_prefix="multiselect")
    storage.read.return_value = pd.DataFrame({
        "question": ["Select all that apply"] * len(labels),
        "choices": [["red", "blue", "yellow", "green"]] * len(labels),
        "labels": labels,
        "generated_ans": predictions,
    })
    path = tmp_path / "stats.json"
    UnifiedBenchDatasetEvaluator(
        eval_type="key3_q_choices_as", eval_result_path=str(path), prompt_template=None
    ).run(storage, input_question_key="question", input_choices_key="choices", input_labels_key="labels")
    storage.write.assert_called_once()
    return storage.write.call_args.args[0], json.loads(path.read_text(encoding="utf-8"))[0]


def test_micro_f1_counts_choices_across_valid_questions(tmp_path):
    result, stats = _evaluate(tmp_path, [[0], [1, 2, 3], [0]], ["A", "A", ""])

    assert result["eval_valid"].tolist() == [True, True, False]
    assert result["eval_score"].iloc[:2].tolist() == [1.0, 0.0]
    assert stats["metric"] == "micro_f1"
    assert stats["total_samples"] == 3
    assert stats["valid_samples"] == 2
    # One TP, one FP and three FN. Averaging the two row scores gives 1/2.
    assert stats["micro_f1_mean"] == pytest.approx(1 / 3)


def test_micro_f1_counts_partial_matches_and_deduplicates_choices(tmp_path):
    result, stats = _evaluate(tmp_path, [[0], [0, 1, 2]], ["A", "[0, 2, 2, 3]"])

    assert result["eval_score"].tolist() == pytest.approx([1.0, 2 / 3])
    assert json.loads(result["eval_pred"].iloc[1])["pred_set"] == [0, 2, 3]
    # Three matches across four predicted and four reference labels.
    assert stats["micro_f1_mean"] == pytest.approx(3 / 4)


def test_empty_sets_still_count_false_positives_and_negatives(tmp_path):
    result, stats = _evaluate(tmp_path, [[0], [], [1, 2], []], ["A", "[1]", "[]", "[]"])

    assert result["eval_valid"].all()
    assert stats["valid_samples"] == 4
    # The second question contributes one FP and the third contributes two FN.
    assert stats["micro_f1_mean"] == pytest.approx(2 / 5)


@pytest.mark.parametrize(
    "labels, predictions, valid", [([], [], 0), ([[0]], [""], 0), ([[]], ["[]"], 1)]
)
def test_zero_denominator_gives_zero_micro_f1(tmp_path, labels, predictions, valid):
    _, stats = _evaluate(tmp_path, labels, predictions)

    assert stats["valid_samples"] == valid
    assert stats["micro_f1_mean"] == 0.0
