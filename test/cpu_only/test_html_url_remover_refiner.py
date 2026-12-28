import pandas as pd
import pytest

from dataflow.operators.general_text import HtmlUrlRemoverRefiner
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
        return "memory://html-url-remover-refiner"


def refine(text):
    storage = MemoryStorage(pd.DataFrame({"text": [text]}))
    HtmlUrlRemoverRefiner().run(storage, input_key="text")
    return storage.result["text"].tolist()[0]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'See <a href="https://example.com/docs">the docs</a> for more <b>details</b>.',
            "See the docs for more details.",
        ),
        ("<p>Read <a href='https://example.com'>this guide</a>.</p>", "Read this guide."),
        ('<img src="https://example.com/a.png"> A cat on a mat.', " A cat on a mat."),
        ("<ul><li>https://example.com</li><li>Second item</li></ul>", "Second item"),
    ],
)
def test_text_next_to_a_url_in_html_is_kept(text, expected):
    assert refine(text) == expected


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Visit https://example.com/a?b=1&c=2#d today", "Visit  today"),
        ("Visit <https://example.com> today", "Visit  today"),
        ("https://example.com/中文\n\nNext line", "Next line"),
        ("Plain text stays.", "Plain text stays."),
    ],
)
def test_urls_are_still_removed(text, expected):
    assert refine(text) == expected
