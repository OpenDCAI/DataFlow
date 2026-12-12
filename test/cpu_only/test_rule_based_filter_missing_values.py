"""Rule-based text filters must drop missing cells instead of crashing.

A JSONL row without the text field, or with ``null``, is read back by pandas
as NaN. ``if text:`` is True for NaN, so the string method that follows raised
and aborted the whole run.
"""

import numpy as np
import pandas as pd
import pytest

from dataflow.operators.general_text.filter import rule_based_filter as filters


pytestmark = pytest.mark.cpu

TEXT = "A complete sentence here. Another full sentence follows. And a third one ends it."

FILTERS = [
    ("ColonEndFilter", {}),
    ("SentenceNumberFilter", {}),
    ("LineEndWithEllipsisFilter", {}),
    ("ContentNullFilter", {}),
    ("SymbolWordRatioFilter", {}),
    ("AlphaWordsFilter", {"threshold": 0.1, "use_tokenizer": False}),
    ("HtmlEntityFilter", {}),
    ("IDCardFilter", {}),
    ("NoPuncFilter", {}),
    ("SpecialCharacterFilter", {}),
    ("WatermarkFilter", {}),
    ("MeanWordLengthFilter", {}),
    ("StopWordFilter", {"threshold": 0.1, "use_tokenizer": False}),
    ("CurlyBracketFilter", {}),
    ("CapitalWordsFilter", {}),
    ("LoremIpsumFilter", {}),
    ("UniqueWordsFilter", {}),
    ("CharNumberFilter", {"threshold": 10}),
    ("LineStartWithBulletpointFilter", {}),
    ("LineWithJavascriptFilter", {}),
]


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.result = None

    def read(self, output_type):
        assert output_type == "dataframe"
        return self.dataframe

    def write(self, dataframe):
        self.result = dataframe
        return "memory://rule_based_filter"


@pytest.mark.parametrize("name,kwargs", FILTERS, ids=[name for name, _ in FILTERS])
def test_missing_text_cells_are_filtered_out(name, kwargs):
    frame = pd.DataFrame({"id": [1, 2, 3], "text": [TEXT, np.nan, None]})
    storage = MemoryStorage(frame)

    getattr(filters, name)(**kwargs).run(storage, input_key="text")

    assert storage.result["id"].tolist() == [1]
