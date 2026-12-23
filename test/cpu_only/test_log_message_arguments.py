import logging

import pandas as pd
import pytest

from dataflow.core import LLMServingABC
from dataflow.operators.conversations.generate.func_call_generators import (
    MultiTurnConversationGenerator,
)
from dataflow.operators.knowledge_cleaning.generate import mineru_operators


class _Recorder(logging.Handler):
    """Formats each record the way a real handler does and keeps what comes out."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []
        self.format_errors = []

    def emit(self, record):
        try:
            self.messages.append(record.getMessage())
        except TypeError as exc:
            self.format_errors.append((record.msg, str(exc)))


@pytest.fixture
def recorder():
    handler = _Recorder()
    logger = logging.getLogger("DataFlow")
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


class _FakeServing(LLMServingABC):
    def start_serving(self):
        pass

    def cleanup(self):
        pass

    def generate_from_input(self, user_inputs, system_prompt=""):
        return ["user text" for _ in user_inputs]

    def generate_from_conversations(self, conversations):
        return [None for _ in conversations]


class _FakeStorage:
    def __init__(self, df):
        self.df = df
        self.written = None

    def read(self, output_type="dataframe"):
        return self.df.copy()

    def write(self, data):
        self.written = data


@pytest.mark.cpu
def test_non_string_assistant_output_warning_formats(recorder):
    df = pd.DataFrame({"task": ["t"], "sub": ["s"], "funcs": ["f"]})
    storage = _FakeStorage(df)
    op = MultiTurnConversationGenerator(_FakeServing())

    op.run(storage, "task", ["sub"], "funcs")

    assert recorder.format_errors == []
    assert any("'text' is not a string" in m and "None" in m for m in recorder.messages)


class _Parser(mineru_operators.MinerUABC):
    def _batch_parse_pdf_with_mineru(self, *args, **kwargs):
        raise NotImplementedError


@pytest.mark.cpu
def test_extract_failure_error_formats(recorder, monkeypatch, tmp_path):
    raw = tmp_path / "page.html"
    raw.write_text("<html></html>", encoding="utf-8")
    out = tmp_path / "out.md"
    # trafilatura returns None for a page it cannot extract; writing None raises
    monkeypatch.setattr(mineru_operators, "extract", lambda *a, **k: None)
    op = _Parser(intermediate_dir=str(tmp_path / "mid"))

    op._parse_xml_to_md(raw_file=str(raw), output_file=str(out))

    assert recorder.format_errors == []
    assert any(
        "Error during extract this file or link" in m and "write()" in m
        for m in recorder.messages
    )
