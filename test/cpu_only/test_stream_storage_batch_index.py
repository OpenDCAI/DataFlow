"""Streaming batches must be indexed from 0, like materialized batches."""

import json

import pandas as pd
import pytest

from dataflow.core import OperatorABC
from dataflow.pipeline import StreamBatchedPipelineABC
from dataflow.utils.storage import BatchedFileStorage, StreamBatchedFileStorage


pytestmark = pytest.mark.cpu


def write_source(path, count):
    frame = pd.DataFrame({"value": list(range(count))})
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_json(path, orient="records", lines=True)


@pytest.mark.parametrize("cls", [BatchedFileStorage, StreamBatchedFileStorage])
@pytest.mark.parametrize("extension", ["jsonl", "csv"])
def test_every_batch_has_a_zero_based_index(tmp_path, cls, extension):
    source = tmp_path / f"source.{extension}"
    write_source(source, 5)
    storage = cls(str(source), cache_path=str(tmp_path / "cache")).step()
    storage.batch_size = 2

    batches = list(storage.iter_batches())

    assert [batch.index.tolist() for batch in batches] == [[0, 1], [0, 1], [0]]


class DoubleByPosition(OperatorABC):
    """Writes results by row position, as many built-in operators do."""

    def run(self, storage, input_key="value", output_key="result"):
        frame = storage.read("dataframe")
        values = frame[input_key]
        frame[output_key] = None
        for i in range(len(values)):
            frame.at[i, output_key] = int(values[i]) * 2
        storage.write(frame)


class DoublePipeline(StreamBatchedPipelineABC):
    def __init__(self, source, cache):
        super().__init__()
        self.storage = StreamBatchedFileStorage(str(source), cache_path=str(cache))
        self.double = DoubleByPosition()

    def forward(self):
        self.double.run(self.storage.step())


def test_stream_pipeline_runs_positional_operator_on_every_batch(tmp_path):
    source = tmp_path / "source.jsonl"
    write_source(source, 5)
    pipeline = DoublePipeline(source, tmp_path / "cache")
    pipeline.compile()

    pipeline.forward(batch_size=2, resume_from_last=False)

    with open(tmp_path / "cache" / "dataflow_cache_step_step1.jsonl", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert rows == [{"value": i, "result": i * 2} for i in range(5)]
