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
    def __init__(self, storage, steps=1):
        super().__init__()
        self.storage = storage
        self.steps = steps
        self.lower = LowercaseRefiner()

    def forward(self):
        for _ in range(self.steps):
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


@pytest.mark.parametrize("resume_from_last", [False, True])
def test_resume_skips_output_check_for_completed_step(tmp_path, resume_from_last):
    source = tmp_path / "p_step1.jsonl"
    original = b'{"text":"ABC"}\n'
    source.write_bytes(original)
    pipeline = Lower(FileStorage(str(source), str(tmp_path), "p"), steps=2)
    pipeline.compile()

    if resume_from_last:
        cursor = tmp_path / "p_last_success_step.txt"
        cursor.write_text("1,0\n")
        pipeline.forward()
        # The legacy cursor advances past the final DATASET-OUTPUT node too.
        assert cursor.read_text().strip() == "3,0"
    else:
        pipeline.forward(resume_step=1, resume_from_last=False)

    assert source.read_bytes() == original
    assert json.loads((tmp_path / "p_step2.jsonl").read_text())["text"] == "abc"


def test_resume_checks_all_pending_outputs_before_writing(tmp_path):
    source = tmp_path / "p_step3.jsonl"
    original = b'{"text":"ABC"}\n'
    source.write_bytes(original)
    (tmp_path / "p_step1.jsonl").write_bytes(original)
    pipeline = Lower(FileStorage(str(source), str(tmp_path), "p"), steps=3)
    pipeline.compile()

    with pytest.raises(ValueError, match="source"):
        pipeline.forward(resume_step=1, resume_from_last=False)

    assert source.read_bytes() == original
    assert not (tmp_path / "p_step2.jsonl").exists()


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
