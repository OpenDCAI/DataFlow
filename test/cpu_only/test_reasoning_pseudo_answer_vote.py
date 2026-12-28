import pandas as pd
import pytest

from dataflow.operators.reasoning.generate.reasoning_pseudo_answer_generator import ReasoningPseudoAnswerGenerator
from dataflow.utils.storage import DataFlowStorage


class SpyStorage(DataFlowStorage):
    def __init__(self, dataframe: pd.DataFrame):
        self.dataframe = dataframe.copy()
        self.result = None

    def get_keys_from_dataframe(self) -> list[str]:
        return self.dataframe.columns.tolist()

    def read(self, output_type="dataframe"):
        return self.dataframe.copy()

    def write(self, data):
        self.result = data.copy()
        return "memory://pseudo-answer"


class ScriptedServing:
    """Returns one scripted response per row for each generation round."""

    def __init__(self, rounds):
        self.rounds = rounds
        self.calls = 0

    def generate_from_input(self, user_inputs, system_prompt=""):
        responses = self.rounds[self.calls]
        self.calls += 1
        assert len(responses) == len(user_inputs)
        return list(responses)


@pytest.mark.cpu
def test_responses_without_an_answer_do_not_win_the_vote():
    storage = SpyStorage(pd.DataFrame({"instruction": ["q0", "q1", "q2"]}))
    serving = ScriptedServing(
        [
            ["I ran out of tokens while", "hmm, not sure", "So \\boxed{7}"],
            ["Let me think about", "still thinking", "So \\boxed{7}"],
            ["So \\boxed{5}", "no idea", "So \\boxed{8}"],
        ]
    )

    ReasoningPseudoAnswerGenerator(llm_serving=serving, max_times=3).run(storage)

    result = storage.result
    # q1 never produced an answer, so it is dropped instead of getting "" as its pseudo answer.
    assert result["instruction"].tolist() == ["q0", "q2"]
    assert result["pseudo_answer_value"].tolist() == ["5", "7"]
    assert result["pseudo_correct_solution_example"].tolist() == ["So \\boxed{5}", "So \\boxed{7}"]
    assert result["pseudo_solutions"].tolist() == [["So \\boxed{5}"], ["So \\boxed{7}", "So \\boxed{7}"]]
    assert result["pseudo_answers"].tolist()[0] == ["", "", "5"]


@pytest.mark.cpu
@pytest.mark.parametrize("index", [[1, 2], [0, 2]])
def test_pseudo_answers_stay_aligned_after_filtering(index):
    storage = SpyStorage(pd.DataFrame({"instruction": ["q0", "q1"]}, index=index))
    serving = ScriptedServing([["no answer", r"So \boxed{42}"]])

    ReasoningPseudoAnswerGenerator(llm_serving=serving, max_times=1).run(storage)

    result = storage.result
    assert result["instruction"].tolist() == ["q1"]
    assert result["pseudo_answer_value"].tolist() == ["42"]
    assert result["pseudo_correct_solution_example"].tolist() == [r"So \boxed{42}"]
