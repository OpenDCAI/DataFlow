import json

import pytest

from dataflow.operators.general_text import LowercaseRefiner
from dataflow.pipeline import BatchedPipelineABC
from dataflow.utils.storage import (
    BatchedFileStorage,
    FileStorage,
    LazyFileStorage,
    StreamBatchedFileStorage,
)

pytestmark = pytest.mark.cpu


class Lower(BatchedPipelineABC):
    def __init__(self, storage):
        super().__init__()
        self.storage = storage
        self.lower = LowercaseRefiner()

    def forward(self):
        self.lower.run(self.storage.step(), input_key="text")


@pytest.mark.parametrize("cls", [FileStorage, BatchedFileStorage, StreamBatchedFileStorage, LazyFileStorage])
@pytest.mark.parametrize("mode", ["no_step", "manual", "automatic", "separate"])
def test_source_bytes_are_preserved(tmp_path, cls, mode):
    path = tmp_path / ("p_step1.jsonl" if mode in ("manual", "automatic") else "input.jsonl")
    original = b'{"text":"ABC"}\n'
    path.write_bytes(original)
    opt = {"save_on_exit": False} if cls is LazyFileStorage else {}
    storage = cls(str(path), str(tmp_path), "p", **opt)
    if mode == "separate":
        LowercaseRefiner().run(storage.step(), input_key="text")
        if opt:
            storage.flush_all()
        assert json.loads((tmp_path / "p_step1.jsonl").read_text())["text"] == "abc"
    else:
        with pytest.raises(ValueError, match="step|source"):
            if mode == "no_step":
                storage.write([{"text": "new"}])
            elif mode == "manual":
                LowercaseRefiner().run(storage.step(), input_key="text")
            else:
                pipeline = Lower(storage)
                pipeline.compile()
                pipeline.forward(batch_size=1 if issubclass(cls, BatchedFileStorage) else None)
        if opt:
            storage.flush_all()
    assert path.read_bytes() == original


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_source_aliases(tmp_path, link):
    import os

    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"text":"ABC"}\n')
    target = tmp_path / "p_step1.jsonl"
    try:
        (os.link if link == "hardlink" else os.symlink)(source, target)
    except OSError:
        pytest.skip("This filesystem does not allow links")
    with pytest.raises(ValueError, match="source"):
        FileStorage(str(source), str(tmp_path), "p").step().write([{"text": "new"}])
    assert source.read_bytes() == b'{"text":"ABC"}\n'


@pytest.mark.parametrize("batch", [0, 1])
def test_wrapper_batch_cache_cannot_overwrite_source(tmp_path, batch):
    from dataflow.wrapper import BatchWrapper

    source = tmp_path / f"p_step0_batch{batch}.jsonl"
    original = b'{"text":"ONE"}\n{"text":"TWO"}\n'
    source.write_bytes(original)
    storage = FileStorage(str(source), str(tmp_path), "p")
    op = BatchWrapper(LowercaseRefiner(), batch_size=1, batch_cache=True)
    with pytest.raises(ValueError, match="source"):
        op.run(storage.step(), input_key="text")
    assert source.read_bytes() == original
    assert not (tmp_path / "p_step1.jsonl").exists()
