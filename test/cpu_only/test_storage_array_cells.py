"""List-valued cells must survive a storage write instead of becoming strings.

Parquet sources, Parquet caches and HuggingFace ``to_pandas()`` all hand back
list columns as numpy arrays. Writing such a frame must keep the values as
lists, not turn them into their ``str()`` form (for example ``"['x' 'y']"``).
"""

import json

import pandas as pd
import pytest

from dataflow.utils.storage import (
    BatchedFileStorage,
    FileStorage,
    LazyFileStorage,
)


pytestmark = pytest.mark.cpu

ROWS = [
    {
        "text": "a",
        "tags": ["x", "y"],
        "ids": [1, 2],
        "messages": [{"role": "user", "content": "hi"}],
    },
    {
        "text": "b",
        "tags": ["z"],
        "ids": [3],
        "messages": [{"role": "user", "content": "yo"}],
    },
]


def _parquet_source(tmp_path):
    pytest.importorskip("pyarrow")
    source = tmp_path / "source.parquet"
    pd.DataFrame(ROWS).to_parquet(source, index=False)
    return source


def _read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


@pytest.mark.parametrize("storage_cls", [FileStorage, LazyFileStorage, BatchedFileStorage])
def test_write_keeps_list_cells_read_from_parquet(tmp_path, storage_cls):
    source = _parquet_source(tmp_path)
    kwargs = {"save_on_exit": False} if storage_cls is LazyFileStorage else {}
    storage = storage_cls(
        str(source), cache_path=str(tmp_path / "cache"), cache_type="jsonl", **kwargs
    ).step()

    frame = storage.read("dataframe")
    path = storage.write(frame)
    if storage_cls is LazyFileStorage:
        storage.flush_all()

    assert _read_jsonl(path) == ROWS


def test_parquet_cache_keeps_list_cells_across_steps(tmp_path):
    pytest.importorskip("pyarrow")
    source = tmp_path / "source.jsonl"
    pd.DataFrame(ROWS).to_json(source, orient="records", lines=True)
    storage = FileStorage(
        str(source), cache_path=str(tmp_path / "cache"), cache_type="parquet"
    )

    for _ in range(3):
        step = storage.step()
        step.write(step.read("dataframe"))

    result = storage.step().read("dataframe")
    assert [list(value) for value in result["tags"]] == [["x", "y"], ["z"]]
    assert [list(value) for value in result["ids"]] == [[1, 2], [3]]
