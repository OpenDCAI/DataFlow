import json
import os

import pytest

from dataflow.operators.general_text import LowercaseRefiner
from dataflow.pipeline import BatchedPipelineABC, PipelineABC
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


def two_steps(base, first, second):
    class TwoSteps(base):
        def __init__(self):
            super().__init__()
            self.lower = LowercaseRefiner()

        def forward(self):
            self.lower.run(first.step(), input_key="text")
            self.lower.run(second.step(), input_key="text")

    pipeline = TwoSteps()
    pipeline.compile()
    return pipeline


@pytest.mark.parametrize("base", [PipelineABC, BatchedPipelineABC])
@pytest.mark.parametrize("reverse", [False, True])
def test_output_cannot_overwrite_another_storage_input(tmp_path, base, reverse):
    source = tmp_path / "p_step1.jsonl"
    other = tmp_path / "other.jsonl"
    original = b'{"text":"KEEP"}\n'
    source.write_bytes(original)
    other.write_bytes(b'{"text":"OTHER"}\n')
    a = FileStorage(str(source), str(tmp_path), "safe")
    b = FileStorage(str(other), str(tmp_path), "p")
    pipeline = two_steps(base, b, a) if reverse else two_steps(base, a, b)

    with pytest.raises(ValueError, match="source"):
        pipeline.forward()

    assert source.read_bytes() == original
    assert not (tmp_path / "safe_step1.jsonl").exists()


@pytest.mark.parametrize("base", [PipelineABC, BatchedPipelineABC])
def test_output_cannot_create_another_storage_input(tmp_path, base):
    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"text":"ABC"}\n')
    # Windows path comparisons must ignore case even before the file exists.
    missing = tmp_path / ("P_STEP1.jsonl" if os.name == "nt" else "p_step1.jsonl")
    first = FileStorage(str(source), str(tmp_path), "p")
    second = FileStorage(str(missing), str(tmp_path), "q")
    pipeline = two_steps(base, first, second)

    with pytest.raises(ValueError, match="source"):
        pipeline.forward()

    assert not missing.exists()
    assert not (tmp_path / "q_step1.jsonl").exists()


def test_shared_storage_chain_can_rerun(tmp_path):
    source = tmp_path / "input.jsonl"
    for text in ("ABC", "UPDATED"):
        source.write_text(json.dumps({"text": text}) + "\n")
        storage = FileStorage(str(source), str(tmp_path), "p")
        two_steps(PipelineABC, storage, storage).forward()

        assert json.loads((tmp_path / "p_step2.jsonl").read_text()) == {"text": text.lower()}
        assert json.loads(source.read_text()) == {"text": text}


def test_resume_keeps_skipped_input_protected_from_other_writers(tmp_path):
    source = tmp_path / "source.jsonl"
    original = b'{"text":"KEEP"}\n'
    source.write_bytes(original)
    os.link(source, tmp_path / "p_step1.jsonl")
    other = tmp_path / "other.jsonl"
    other.write_bytes(b'{"text":"OTHER"}\n')
    first = BatchedFileStorage(str(source), str(tmp_path), "safe")
    second = BatchedFileStorage(str(other), str(tmp_path), "p")

    with pytest.raises(ValueError, match="source"):
        two_steps(BatchedPipelineABC, first, second).forward(
            resume_step=1, resume_from_last=False, batch_size=1
        )

    assert source.read_bytes() == original


@pytest.mark.parametrize("name", ["p_last_success_step.txt", ".lock", "manifest.json"])
def test_checkpoint_metadata_cannot_alias_input(tmp_path, name):
    source = tmp_path / "input.jsonl"
    original = b'{"text":"ABC"}\n'
    source.write_bytes(original)
    os.link(source, tmp_path / name)
    pipeline = Lower(FileStorage(str(source), str(tmp_path), "p"))
    pipeline.compile()

    with pytest.raises(ValueError, match="source"):
        if name.endswith(".txt"):
            # An existing cache without a manifest selects the legacy cursor.
            (tmp_path / "p_step1.jsonl").write_bytes(b"")
            pipeline.forward()
        else:
            pipeline.forward(checkpoint_dir=tmp_path, checkpoint_config={})

    assert source.read_bytes() == original


@pytest.mark.parametrize("alias", ["p_step1.jsonl", "manifest.json"])
def test_automatic_checkpoint_lock_cannot_modify_other_files(tmp_path, alias):
    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"text":"ABC"}\n')
    directory = tmp_path / ".dataflow_checkpoint"
    directory.mkdir()
    (directory / "manifest.json").write_bytes(b"{}")
    target = tmp_path / alias if alias == "p_step1.jsonl" else directory / alias
    target.write_bytes(b"unchanged")
    os.link(target, directory / ".lock")
    pipeline = Lower(FileStorage(str(source), str(tmp_path), "p"))
    pipeline.compile()

    with pytest.raises(ValueError, match="conflicts"):
        pipeline.forward()

    assert target.read_bytes() == b"unchanged"
