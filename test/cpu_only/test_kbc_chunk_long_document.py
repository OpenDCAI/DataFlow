import json

import pandas as pd
import pytest

from dataflow.operators.knowledge_cleaning.generate import (
    kbc_chunk_generator,
    kbc_chunk_generator_batch,
)


class WordTokenizer:
    """Offline stand-in for the Hugging Face tokenizer: one token per word."""

    model_max_length = 50

    def encode(self, text):
        return text.split()


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe

    def read(self, output_type="dataframe"):
        return self.dataframe

    def write(self, dataframe):
        self.dataframe = dataframe


def split_document(monkeypatch, tmp_path, text, batch, split_method):
    module = kbc_chunk_generator_batch if batch else kbc_chunk_generator
    operator_class = (
        module.KBCChunkGeneratorBatch if batch else module.KBCChunkGenerator
    )
    monkeypatch.setattr(
        module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: WordTokenizer()
    )
    path = tmp_path / "doc.md"
    path.write_bytes(text.encode("utf-8"))

    storage = MemoryStorage(pd.DataFrame({"text_path": [str(path)]}))
    operator = operator_class(
        chunk_size=100, chunk_overlap=0, split_method=split_method
    )
    operator.run(storage)

    if batch:
        chunk_path = storage.dataframe["chunk_path"].iloc[0]
        with open(chunk_path, encoding="utf-8") as f:
            return [chunk["raw_chunk"] for chunk in json.load(f)]
    return storage.dataframe["raw_chunk"].tolist()


@pytest.mark.cpu
@pytest.mark.parametrize("split_method", ["sentence", "recursive"])
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("sections", [1, 20], ids=["short", "over_model_max_length"])
def test_chunks_keep_document_whitespace(
    monkeypatch, tmp_path, sections, batch, split_method
):
    text = "\n# Guide\n\n" + "".join(
        f"## Section {i}\n\nInstall it first. 先安装。\n\n"
        f"```python\ndef load(path):\n    return open(path).read()\n```\n\n"
        f"| option | default |\n|---|---|\n| retries | {i} |\n\n"
        for i in range(sections)
    )
    # Documents longer than model_max_length are pre-split before chunking.
    assert (len(text.split()) > WordTokenizer.model_max_length) == (sections > 1)

    chunks = split_document(monkeypatch, tmp_path, text, batch, split_method)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert "".join(chunks).strip() == text.strip()
