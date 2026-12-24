import pandas as pd
import pytest

from dataflow.operators.general_text.filter.rule_based_filter import WatermarkFilter


pytestmark = pytest.mark.cpu


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.result = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, dataframe):
        self.result = dataframe
        return "memory://watermark_filter"


def _keep(texts, **kwargs):
    storage = MemoryStorage(pd.DataFrame({"text": texts}))
    WatermarkFilter(**kwargs).run(storage, input_key="text")
    return storage.result["text"].tolist()


def test_default_keywords():
    assert _keep(["Copyright 2024 ACME", "A plain sentence."]) == ["A plain sentence."]


def test_keywords_are_not_regular_expressions():
    texts = ["(c) 2024 ACME", "A nice cat.", "photo by a.com", "a common word"]

    assert _keep(texts, watermarks=["(c)", "a.com"]) == ["A nice cat.", "a common word"]
