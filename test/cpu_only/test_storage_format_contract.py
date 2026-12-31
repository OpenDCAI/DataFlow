"""Verify file-format read/write and batch append contracts."""

import csv

import pandas as pd
import pytest

from dataflow.utils.storage import (
    BatchedFileStorage,
    FileStorage,
    StreamBatchedFileStorage,
)


pytestmark = pytest.mark.cpu


ROWS = pd.DataFrame(
    {
        "id": [1, 2, 3, 4, 5],
        "text": ["a", "b", "c", "d", "e"],
    }
)


def write_source(path, file_type):
    """Create a small source file in the format under test."""
    if file_type == "json":
        ROWS.to_json(path, orient="records", force_ascii=False, indent=2)
    elif file_type == "jsonl":
        ROWS.to_json(path, orient="records", lines=True, force_ascii=False)
    elif file_type == "csv":
        ROWS.to_csv(path, index=False)
    elif file_type == "parquet":
        pytest.importorskip("pyarrow")
        ROWS.to_parquet(path, index=False)
    elif file_type == "pickle":
        ROWS.to_pickle(path)
    elif file_type == "xlsx":
        pytest.importorskip("openpyxl")
        ROWS.to_excel(path, index=False)
    else:
        raise AssertionError(file_type)


@pytest.mark.parametrize(
    "file_type", ["json", "jsonl", "csv", "parquet", "pickle", "xlsx"]
)
def test_file_storage_roundtrip_is_whole_file_replace(tmp_path, file_type):
    source = tmp_path / f"source.{file_type}"
    write_source(source, file_type)
    storage = FileStorage(
        str(source), cache_path=str(tmp_path / "cache"), cache_type=file_type
    ).step()

    assert storage.read("dataframe")["id"].tolist() == [1, 2, 3, 4, 5]
    storage.write(storage.read("dataframe"))

    changed = ROWS.copy()
    changed.loc[0, "id"] = 99
    storage.write(changed)
    output = storage._get_cache_file_path(1)
    reread = FileStorage(
        output, cache_path=str(tmp_path / "reread"), cache_type=file_type
    ).step().read("dataframe")

    assert reread["id"].tolist() == [99, 2, 3, 4, 5]


@pytest.mark.parametrize("extension", ["xlsx", "XLSX"])
def test_file_storage_reads_excel_with_default_cache(tmp_path, extension):
    source = tmp_path / f"source.{extension}"
    write_source(source, "xlsx")
    storage = FileStorage(str(source), cache_path=str(tmp_path / "cache")).step()

    rows = storage.read("dict")
    assert rows == ROWS.to_dict(orient="records")
    storage.write(rows)
    assert storage.step().read("dict") == rows


@pytest.mark.parametrize(
    "storage_cls", [BatchedFileStorage, StreamBatchedFileStorage]
)
@pytest.mark.parametrize("file_type", ["jsonl", "csv"])
def test_batched_storage_appends_jsonl_and_csv_batches(
    tmp_path, storage_cls, file_type
):
    source = tmp_path / f"source.{file_type}"
    write_source(source, file_type)
    storage = storage_cls(
        str(source), cache_path=str(tmp_path / "cache"), cache_type=file_type
    ).step()
    storage.batch_size = 2

    for batch, frame in enumerate(storage.iter_batches()):
        storage.batch_step = batch
        storage._active_batch = frame
        try:
            storage.write(frame)
        finally:
            storage._active_batch = None

    output = storage._get_cache_file_path(1)
    reread = FileStorage(
        output, cache_path=str(tmp_path / "reread"), cache_type=file_type
    ).step().read("dataframe")
    assert reread["id"].tolist() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("storage_cls", [BatchedFileStorage, StreamBatchedFileStorage])
def test_csv_append_aligns_columns_and_preserves_empty_records(tmp_path, storage_cls):
    storage = storage_cls("", str(tmp_path), "p", "csv").step()
    name = 'text, "quoted"\nfield'
    batches = [[{1: "first", name: "a"}], [{name: "b", 1: "second"}], [{}], []]
    for step, batch in enumerate(batches):
        storage.batch_step = step
        storage.write(batch)

    with (tmp_path / "p_step1.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["1", name], ["first", "a"], ["second", "b"], ["", ""]
        ]


@pytest.mark.parametrize("storage_cls", [BatchedFileStorage, StreamBatchedFileStorage])
def test_csv_append_rejects_ambiguous_column_names(tmp_path, storage_cls):
    storage = storage_cls("", str(tmp_path), "p", "csv").step()
    storage.write([{1: "original"}])
    storage.batch_step = 1
    with pytest.raises(ValueError, match="unique"):
        storage.write([{1: "a", "1": "b"}])
    assert (tmp_path / "p_step1.csv").read_text(encoding="utf-8") == "1\noriginal\n"


def test_empty_csv_append_is_a_noop(tmp_path):
    storage = BatchedFileStorage("", str(tmp_path), "p", "csv").step()
    storage.batch_step = 1
    output = tmp_path / "p_step1.csv"
    storage.write([])
    assert not output.exists()
    output.write_bytes(b"id\n1\n")
    storage.write(pd.DataFrame(columns=[1, "1"]))
    assert output.read_bytes() == b"id\n1\n"


@pytest.mark.parametrize(
    "storage_cls", [BatchedFileStorage, StreamBatchedFileStorage]
)
@pytest.mark.parametrize("file_type", ["json", "parquet", "pickle", "xlsx"])
def test_batched_storage_rejects_non_append_formats(tmp_path, storage_cls, file_type):
    with pytest.raises(ValueError, match="only supports 'jsonl' and 'csv'"):
        storage_cls(str(tmp_path / "source.jsonl"), cache_type=file_type)
