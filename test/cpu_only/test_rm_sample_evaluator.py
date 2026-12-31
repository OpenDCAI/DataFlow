from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
)

from dataflow.operators.text_sft import RMSampleEvaluator


@pytest.mark.cpu
@pytest.mark.parametrize("scores", [[-1.25], [-1.25, 2.5]])
def test_reward_scores_preserve_batch_dimension(monkeypatch, scores):
    # The reward model returns one raw logit per instruction-response pair.
    logits = torch.tensor(scores).unsqueeze(-1)
    model = Mock()
    model.to.return_value = model
    model.return_value.logits = logits
    tokenizer = Mock(return_value=BatchEncoding({"input_ids": torch.ones_like(logits)}))
    monkeypatch.setattr(
        AutoModelForSequenceClassification, "from_pretrained", Mock(return_value=model)
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))

    rows = pd.DataFrame(
        {
            "instruction": ["Name a color"] * len(scores),
            "output": ["blue", "red"][: len(scores)],
        }
    )
    assert RMSampleEvaluator(device="cpu").eval(rows) == scores
