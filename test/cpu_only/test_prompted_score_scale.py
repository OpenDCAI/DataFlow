"""PromptedEvaluator/PromptedFilter must honour score scales other than 1-5.

The docs say the scale "can vary depending on the system_prompt", but every
score above 5 was parsed as the failure value 0, so a 1-10 prompt lost all
of its high scores and PromptedFilter(min_score=7, max_score=10) kept nothing.
"""

import pandas as pd
import pytest

from dataflow.operators.core_text import PromptedEvaluator, PromptedFilter


pytestmark = pytest.mark.cpu

TEN_POINT = "Please evaluate the quality of this data on a scale from 1 to 10."


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.result = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, dataframe):
        self.result = dataframe
        return "memory://prompted_score_scale"


class FixedServing:
    def __init__(self, responses):
        self.responses = responses

    def generate_from_input(self, user_inputs=None, system_prompt=None, json_schema=None, **kwargs):
        assert len(user_inputs) == len(self.responses)
        return list(self.responses)


def _frame():
    return pd.DataFrame({"raw_content": ["a", "b", "c", "d"]})


def test_filter_keeps_rows_scored_above_five_on_a_ten_point_scale():
    storage = MemoryStorage(_frame())
    serving = FixedServing(["9", "3", "10", "7"])

    PromptedFilter(serving, system_prompt=TEN_POINT, min_score=7, max_score=10).run(storage)

    assert storage.result["raw_content"].tolist() == ["a", "c", "d"]
    assert storage.result["eval"].tolist() == [9, 10, 7]


def test_evaluator_reports_scores_on_the_configured_scale():
    storage = MemoryStorage(_frame())
    serving = FixedServing(["9", "3", "11", "no score"])

    PromptedEvaluator(serving, system_prompt=TEN_POINT, min_score=1, max_score=10).run(storage)

    assert storage.result["eval"].tolist() == [9, 3, 0, 0]


def test_default_scale_is_still_one_to_five():
    storage = MemoryStorage(_frame())
    serving = FixedServing(["5", "6", "1", "0"])

    PromptedEvaluator(serving).run(storage)

    assert storage.result["eval"].tolist() == [5, 0, 1, 0]
