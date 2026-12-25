import json

import pandas as pd
import pytest

from dataflow.operators.text_sft.generate.sft_generator_from_seed import (
    SFTGeneratorSeed,
    extract_json_object,
)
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
        return "memory://sft-seed"


class FakeServing:
    def __init__(self, outputs):
        self.outputs = outputs

    def generate_from_input(self, user_inputs, system_prompt=""):
        assert len(user_inputs) == len(self.outputs)
        return list(self.outputs)


CODE_RECORD = {
    "instruction": "Write a Python function that counts words.",
    "output": "def count(words):\n    counts = {}\n    for w in words:\n        counts[w] = counts.get(w, 0) + 1\n    return counts",
}
MATH_RECORD = {
    "instruction": "What is one half plus one quarter?",
    "output": "$\\frac{1}{2} + \\frac{1}{4} = \\frac{3}{4}$",
}
NESTED_RECORD = {
    "instruction": "Return the config as JSON.",
    "output": "ok",
    "meta": {"source": "doc"},
}


@pytest.mark.cpu
@pytest.mark.parametrize("record", [CODE_RECORD, MATH_RECORD, NESTED_RECORD])
def test_extract_json_object_keeps_braces_inside_values(record):
    model_output = "Here is the sample:\n```json\n" + json.dumps(record, indent=2) + "\n```"
    assert extract_json_object(model_output) == record


@pytest.mark.cpu
def test_extract_json_object_skips_objects_without_required_fields():
    model_output = '{"note": "draft"} then {"instruction": "q", "output": "a"}'
    assert extract_json_object(model_output) == {"instruction": "q", "output": "a"}
    assert extract_json_object("no json here") is None
    assert extract_json_object(None) is None


@pytest.mark.cpu
def test_sft_generator_seed_keeps_rows_whose_output_contains_braces():
    plain = {"instruction": "What is DataFlow?", "output": "A data preparation system."}
    storage = SpyStorage(pd.DataFrame({"raw_content": ["doc-a", "doc-b", "doc-c"]}))
    serving = FakeServing([json.dumps(plain), json.dumps(CODE_RECORD), json.dumps(MATH_RECORD)])

    SFTGeneratorSeed(llm_serving=serving, custom_prompt="").run(storage)

    assert storage.result["instruction"].tolist() == [
        plain["instruction"],
        CODE_RECORD["instruction"],
        MATH_RECORD["instruction"],
    ]
    assert storage.result["output"].tolist()[1] == CODE_RECORD["output"]
    assert storage.result["raw_content"].tolist() == ["doc-a", "doc-b", "doc-c"]
