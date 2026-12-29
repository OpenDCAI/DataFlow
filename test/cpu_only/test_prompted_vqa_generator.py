from unittest.mock import Mock

import pandas as pd
import pytest

from dataflow.operators.core_vision import PromptedVQAGenerator

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "paths, submitted, expected",
    [
        (["a", "b", "c"], ["a", "b", "c"], ["A", "B", "C"]),
        (["", "b", "c"], ["b", "c"], ["", "B", "C"]),
        (["a", "", "c"], ["a", "c"], ["A", "", "C"]),
        (["a", "b", ""], ["a", "b"], ["A", "B", ""]),
        (["a", float("nan"), "c"], ["a", "c"], ["A", "", "C"]),
        ([None, pd.NA, ""], [], ["", "", ""]),
    ],
)
def test_vqa_keeps_answers_with_their_images(paths, submitted, expected):
    # The index may have gaps and repeated labels after upstream processing.
    frame = pd.DataFrame({"image": paths, "id": [1, 2, 3]}, index=[7, 3, 7])
    storage = Mock()
    storage.read.return_value = frame.copy()
    serving = Mock()
    serving.generate_from_input.side_effect = lambda images, prompt: [p.upper() for p in images]

    output = PromptedVQAGenerator(serving, system_prompt="Describe").run(
        storage, input_key="image", output_key="answer"
    )

    assert output == "answer"
    if submitted:
        serving.generate_from_input.assert_called_once_with(submitted, "Describe")
    else:
        serving.generate_from_input.assert_not_called()
    storage.write.assert_called_once()
    pd.testing.assert_frame_equal(storage.write.call_args.args[0], frame.assign(answer=expected))


def test_vqa_writes_empty_output_without_requesting_images():
    storage = Mock()
    storage.read.return_value = pd.DataFrame()
    serving = Mock()

    output = PromptedVQAGenerator(serving).run(storage)

    serving.generate_from_input.assert_not_called()
    storage.write.assert_called_once()
    result = storage.write.call_args.args[0]
    assert result.empty
    assert output == "generated_content"
    assert result.columns.tolist() == [output]


@pytest.mark.parametrize(
    "responses, error, message",
    [
        (["short"], RuntimeError, "expected 2, got 1"),
        (["one", "two", "extra"], RuntimeError, "expected 2, got 3"),
        ("AB", TypeError, "list or tuple"),
    ],
)
def test_vqa_rejects_invalid_responses_before_writing(responses, error, message):
    storage = Mock()
    storage.read.return_value = pd.DataFrame({"raw_content": ["a", "", "c"]})
    serving = Mock()
    serving.generate_from_input.return_value = responses

    with pytest.raises(error, match=message):
        PromptedVQAGenerator(serving).run(storage)

    storage.write.assert_not_called()
