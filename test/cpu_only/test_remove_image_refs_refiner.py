import pandas as pd
import pytest

from dataflow.operators.general_text import RemoveImageRefsRefiner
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
        return "memory://remove-image-refs-refiner"


def refine(texts):
    storage = MemoryStorage(pd.DataFrame({"text": texts}))
    RemoveImageRefsRefiner().run(storage, input_key="text")
    return storage.result["text"].tolist()


@pytest.mark.cpu
def test_words_of_seven_or_more_characters_are_kept():
    texts = [
        "Machine learning algorithms are powerful.",
        "Information retrieval matters",
        "Install Python3 and TensorFlow2 first.",
    ]

    assert refine(texts) == texts


@pytest.mark.cpu
def test_image_references_are_still_removed():
    texts = [
        "See ![](images/a.jpg) the figure",
        "Intro ![](images/3f2a9c0d1e4b.jpg) end",
        "结论 图 1-2：系统架构",
    ]

    assert refine(texts) == [
        "See  the figure",
        "Intro  end",
        "结论 ",
    ]


@pytest.mark.cpu
def test_links_and_file_names_in_parentheses_are_kept():
    texts = [
        "See [our repo](https://github.com) for the code.",
        "Open the notes (README.txt) first.",
        "The scores (data.json) are public.",
        "[data](0123456789abcdef.json)",
        "[photo](0123456789abcdef.jpg)",
        r"\![](images/cat.png)",
        "![](images/report.json)",
    ]

    assert refine(texts) == texts


@pytest.mark.cpu
def test_whole_image_reference_is_removed():
    name = "3f2a9c0d1e4b5a6978" * 3
    texts = [
        f"Intro ![](images/{name.upper()}.jpg) end",
        "Intro ![](images/cat_1.png) end",
        f"cut off ![](images/{name}",
        f"{name}.jpg) the rest",
    ]

    assert refine(texts) == ["Intro  end", "Intro  end", "cut off ", " the rest"]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "image",
    [
        "![](images/cat(1).png)",
        r"![](images/cat\).png)",
        '![](images/cat.png "Photo ) here")',
    ],
)
def test_only_the_image_is_removed(image):
    assert refine([f"See {image} here (Fig. 1)."]) == ["See  here (Fig. 1)."]


@pytest.mark.cpu
def test_incomplete_image_does_not_consume_prose_or_links():
    texts = [
        "(See ![](images/a.png and [docs](guide.md) for details)",
        "(见![](images/a.png说明见[文档](guide.md))",
        "(图![](images/foo.png后续文字)",
    ]

    assert refine(texts) == texts


@pytest.mark.cpu
def test_incomplete_image_does_not_hide_the_next_image():
    text = "(![](images/a.png see ![](images/b.png) and more)"
    assert refine([text]) == ["(![](images/a.png see  and more)"]


@pytest.mark.cpu
def test_only_truncated_hash_image_references_are_removed():
    texts = [
        "0123456789abcdef.json) notes",
        "See ![](images/cat_1.png",
        "See ![](images/deadbeef and more text",
    ]

    assert refine(texts) == texts
    assert refine(["0123456789abcdef.PNG) notes"]) == [" notes"]
