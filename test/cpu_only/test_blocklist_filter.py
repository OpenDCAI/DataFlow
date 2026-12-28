import pandas as pd
import pytest

from dataflow.operators.general_text.filter.blocklist_filter import BlocklistFilter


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
        return "memory://blocklist_filter"


def _keep(monkeypatch, texts, threshold=0):
    monkeypatch.setattr("nltk.data.find", lambda name: name)
    monkeypatch.setattr(BlocklistFilter, "load_blocklist", lambda self: {"foo", "bad phrase", "very bad phrase"})
    storage = MemoryStorage(pd.DataFrame({"text": texts}))
    BlocklistFilter(threshold=threshold).run(storage, input_key="text")
    return storage.result["text"].tolist()


def test_words_and_phrases_are_blocked(monkeypatch):
    texts = ["a clean text", "some foo here", "one Bad  Phrase", "bad", "a bad long phrase", ""]

    assert _keep(monkeypatch, texts) == ["a clean text", "bad", "a bad long phrase"]


def test_every_match_counts_towards_the_threshold(monkeypatch):
    texts = ["foo", "bad phrase", "foo and foo", "foo and bad phrase", "very bad phrase"]

    assert _keep(monkeypatch, texts, threshold=1) == ["foo", "bad phrase"]


def test_shipped_blocklist_phrases_can_match(monkeypatch):
    monkeypatch.setattr("nltk.data.find", lambda name: name)
    operator = BlocklistFilter(threshold=0)
    phrases = [entry for entry in operator.blocklist if " " in entry]
    storage = MemoryStorage(pd.DataFrame({"text": phrases + ["a clean text"]}))

    operator.run(storage, input_key="text")

    assert phrases
    assert storage.result["text"].tolist() == ["a clean text"]
