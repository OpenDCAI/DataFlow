from unittest.mock import patch

import pytest

from dataflow.operators.reasoning.eval.reasoning_token_dataset_evaluator import (
    ReasoningTokenDatasetEvaluator,
)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "lengths, question_median, answer_median",
    [
        ([(5, 1), (1, 4)], 3, 2.5),
        ([(6, 2), (1, 0), (4, 5), (2, 9)], 3, 3.5),
        ([(5, 1), (1, 4), (3, 8)], 3, 4),
        ([], 0, 0),
    ],
)
def test_token_length_medians(lengths, question_median, answer_median):
    samples = [{"question": "q " * q, "answer": "a " * a} for q, a in lengths]
    evaluator = ReasoningTokenDatasetEvaluator("local")
    with patch("transformers.AutoTokenizer.from_pretrained") as load:
        load.return_value.encode.side_effect = lambda text, **kwargs: text.split()
        info = evaluator.get_token_info(samples, "question", "answer", "local")

    assert info["questions_median"] == question_median
    assert info["answers_median"] == answer_median
