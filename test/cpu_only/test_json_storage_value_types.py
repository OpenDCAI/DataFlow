"""JSON and JSONL storage must not reinterpret the values stored in a record."""

import json

import pandas as pd
import pytest

from dataflow.utils.storage import (
    BatchedFileStorage,
    FileStorage,
    LazyFileStorage,
    StreamBatchedFileStorage,
)


pytestmark = pytest.mark.cpu

RECORDS = [
    {
        "id": "00123",
        "golden_answer": "72",
        "score": "1e3",
        "created_at": "2024-01-02",
        "timestamp": 1700000000,
        "count": 3,
        "ratio": 0.5,
        "ok": True,
    },
    {
        "id": "00456",
        "golden_answer": "3.0",
        "score": "007",
        "created_at": "2024-03-04",
        "timestamp": 1700000001,
        "count": 4,
        "ratio": 1.5,
        "ok": False,
    },
]


def write_source(path, extension):
    with open(path, "w", encoding="utf-8") as stream:
        if extension == "json":
            json.dump(RECORDS, stream)
        else:
            for record in RECORDS:
                stream.write(json.dumps(record) + "\n")


def read_first_step(cls, source, tmp_path, extension):
    storage = cls(str(source), cache_path=str(tmp_path / "cache"), cache_type=extension).step()
    if cls is StreamBatchedFileStorage:
        storage.batch_size = len(RECORDS)
        return pd.concat(list(storage.iter_batches()))
    return storage.read("dataframe")


@pytest.mark.parametrize("extension", ["json", "jsonl"])
@pytest.mark.parametrize("cls", [FileStorage, LazyFileStorage])
def test_source_values_keep_their_json_types(tmp_path, cls, extension):
    source = tmp_path / f"source.{extension}"
    write_source(source, extension)

    frame = read_first_step(cls, source, tmp_path, extension)

    assert frame.to_dict(orient="records") == RECORDS


@pytest.mark.parametrize("cls", [BatchedFileStorage, StreamBatchedFileStorage])
def test_batched_source_values_keep_their_json_types(tmp_path, cls):
    source = tmp_path / "source.jsonl"
    write_source(source, "jsonl")

    frame = read_first_step(cls, source, tmp_path, "jsonl")

    assert frame.to_dict(orient="records") == RECORDS


@pytest.mark.parametrize("extension", ["json", "jsonl"])
def test_cached_step_round_trip_keeps_values(tmp_path, extension):
    source = tmp_path / f"source.{extension}"
    write_source(source, extension)
    storage = FileStorage(str(source), cache_path=str(tmp_path / "cache"), cache_type=extension)

    first = storage.step()
    first.write(first.read("dataframe"))
    second = storage.step()

    assert second.read("dataframe").to_dict(orient="records") == RECORDS
