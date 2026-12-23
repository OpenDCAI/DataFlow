from unittest.mock import Mock

import pandas as pd
import pytest

from dataflow.operators.agentic_rag.eval.agenticrag_qaf1_sample_evaluator import (
    AgenticRAGQAF1SampleEvaluator,
)


@pytest.mark.cpu
@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_missing_answers_do_not_interrupt_batch_scoring(missing):
    storage = Mock()
    storage.read.return_value = pd.DataFrame({
        "refined_answer": [missing, "Paris", "Oslo", "New York", "nan"],
        "golden_doc_answer": ["nan", missing, [missing, "Oslo"], "York", "nan"],
    }, dtype=object)

    AgenticRAGQAF1SampleEvaluator().run(storage)

    storage.write.assert_called_once()
    result = storage.write.call_args.args[0]
    assert result["F1Score"].tolist() == pytest.approx([0, 0, 1, 2 / 3, 1])
