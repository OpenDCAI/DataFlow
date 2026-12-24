import pandas as pd
import pytest

spacy = pytest.importorskip("spacy")

from dataflow.operators.general_text import NERRefiner
from dataflow.utils.storage import DataFlowStorage


pytestmark = pytest.mark.cpu


class MemoryStorage(DataFlowStorage):
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.result = None

    def get_keys_from_dataframe(self):
        return self.dataframe.columns.tolist()

    def read(self, output_type="dataframe"):
        assert output_type == "dataframe"
        return self.dataframe.copy()

    def write(self, dataframe):
        self.result = dataframe.copy()
        return "memory://ner-refiner"


def _refine(monkeypatch, texts, patterns):
    nlp = spacy.blank("en")
    nlp.add_pipe("entity_ruler").add_patterns(patterns)
    monkeypatch.setattr(spacy, "load", lambda name: nlp)

    storage = MemoryStorage(pd.DataFrame({"text": texts}))
    NERRefiner().run(storage, input_key="text")
    return storage.result["text"].tolist()


def test_entity_text_inside_other_words_is_kept(monkeypatch):
    patterns = [
        {"label": "PERSON", "pattern": "Art"},
        {"label": "CARDINAL", "pattern": "1"},
        {"label": "DATE", "pattern": "2021"},
    ]

    assert _refine(monkeypatch, ["Art wrote 1 Article in 2021."], patterns) == [
        "[PERSON] wrote [CARDINAL] Article in [DATE]."
    ]


def test_every_entity_is_masked(monkeypatch):
    patterns = [{"label": "GPE", "pattern": "Paris"}, {"label": "ORG", "pattern": "PER"}]

    assert _refine(monkeypatch, ["Paris, PER and Paris."], patterns) == ["[GPE], [ORG] and [GPE]."]
