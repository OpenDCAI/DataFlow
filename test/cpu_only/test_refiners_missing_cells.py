import importlib

import pandas as pd
import pytest

from dataflow.utils.storage import DataFlowStorage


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
        return "memory://refiner-missing-cells"


REFINERS = [
    ("html_entity_refiner", "HtmlEntityRefiner", "a &nbsp; b"),
    ("html_url_remover_refiner", "HtmlUrlRemoverRefiner", "see <b>this</b> http://x.com"),
    ("lowercase_refiner", "LowercaseRefiner", "ABC Def"),
    ("ref_removal_refiner", "ReferenceRemoverRefiner", "text <ref>1</ref> more"),
    ("remove_contractions_refiner", "RemoveContractionsRefiner", "I can't go"),
    ("remove_emoji_refiner", "RemoveEmojiRefiner", "hi \U0001F600"),
    ("remove_emoticons_refiner", "RemoveEmoticonsRefiner", "hi :) there"),
    ("remove_extra_spaces_refiner", "RemoveExtraSpacesRefiner", "a   b    c"),
    ("remove_image_ref_refiner", "RemoveImageRefsRefiner", "a [1,2](@ref) b"),
    ("remove_number_refiner", "RemoveNumberRefiner", "abc 123"),
    ("remove_punctuation_refiner", "RemovePunctuationRefiner", "a, b! c?"),
    ("remove_repetitions_punctuation_refiner", "RemoveRepetitionsPunctuationRefiner", "wow!!! ok"),
    ("remove_stopwords_refiner", "RemoveStopwordsRefiner", "this is a test"),
    ("stemming_lemmatization_refiner", "StemmingLemmatizationRefiner", "running dogs"),
    ("text_normalization_refiner", "TextNormalizationRefiner", "Paid $5 on 01/02/2020"),
]


@pytest.mark.cpu
@pytest.mark.parametrize("module_name, class_name, sample", REFINERS)
def test_missing_cells_pass_through(module_name, class_name, sample):
    module = importlib.import_module(f"dataflow.operators.general_text.refine.{module_name}")
    refiner = getattr(module, class_name)()
    storage = MemoryStorage(pd.DataFrame({"text": [None, float("nan"), sample]}))

    refiner.run(storage, input_key="text")

    result = storage.result["text"].tolist()
    assert len(result) == 3
    assert pd.isna(result[0])
    assert pd.isna(result[1])
    assert isinstance(result[2], str)

def _stub_refiner(module_name, class_name, dependency, **attrs):
    pytest.importorskip(dependency)
    module = importlib.import_module(f"dataflow.operators.general_text.refine.{module_name}")
    cls = getattr(module, class_name)
    refiner = cls.__new__(cls)
    refiner.logger = module.get_logger()
    for name, value in attrs.items():
        setattr(refiner, name, value)
    return refiner


class _Text:
    def __init__(self, text):
        self.text = text


@pytest.mark.cpu
@pytest.mark.parametrize(
    "module_name, class_name, dependency, attrs",
    [
        (
            "ner_refiner",
            "NERRefiner",
            "spacy",
            {"nlp": lambda text: type("Doc", (), {"ents": [], "size": len(text)})()},
        ),
        (
            "pii_anonymize_refiner",
            "PIIAnonymizeRefiner",
            "presidio_analyzer",
            {
                "lang": "en",
                "analyzer": type("A", (), {"analyze": lambda self, text, language: []})(),
                "anonymizer": type("B", (), {"anonymize": lambda self, text, results: _Text(text)})(),
            },
        ),
        (
            "spelling_correction_refiner",
            "SpellingCorrectionRefiner",
            "symspellpy",
            {"max_edit_distance": 2, "sym_spell": type("S", (), {"lookup": lambda self, *a: []})()},
        ),
    ],
)
def test_missing_cells_pass_through_model_backed(module_name, class_name, dependency, attrs):
    refiner = _stub_refiner(module_name, class_name, dependency, **attrs)
    storage = MemoryStorage(pd.DataFrame({"text": [None, float("nan"), "plain text"]}))

    refiner.run(storage, input_key="text")

    result = storage.result["text"].tolist()
    assert pd.isna(result[0])
    assert pd.isna(result[1])
    assert result[2] == "plain text"