"""List-valued cells must survive a storage write instead of becoming strings.

Parquet sources, Parquet caches and HuggingFace ``to_pandas()`` all hand back
list columns as numpy arrays. Writing such a frame must keep the values as
lists, not turn them into their ``str()`` form (for example ``"['x' 'y']"``).
"""

import json

import numpy as np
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


def _jsonl_storage(storage_cls, source):
    kwargs = {"save_on_exit": False} if storage_cls is LazyFileStorage else {}
    return storage_cls(
        str(source), cache_path=str(source.parent / "cache"), cache_type="jsonl", **kwargs
    ).step()


def _write_and_read_jsonl(storage, frame):
    path = storage.write(frame)
    if isinstance(storage, LazyFileStorage):
        storage.flush_all()
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


@pytest.mark.parametrize("storage_cls", [FileStorage, LazyFileStorage, BatchedFileStorage])
def test_write_keeps_list_cells_read_from_parquet(tmp_path, storage_cls):
    storage = _jsonl_storage(storage_cls, _parquet_source(tmp_path))
    assert _write_and_read_jsonl(storage, storage.read("dataframe")) == ROWS


@pytest.mark.parametrize("storage_cls", [FileStorage, LazyFileStorage, BatchedFileStorage])
def test_write_keeps_zero_dimensional_arrays_as_scalars(tmp_path, storage_cls):
    storage = _jsonl_storage(storage_cls, tmp_path / "source.jsonl")
    frame = pd.DataFrame({"count": [np.array(42)], "nested": [{"flag": np.array(True)}]})

    assert _write_and_read_jsonl(storage, frame) == [{"count": 42, "nested": {"flag": True}}]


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
