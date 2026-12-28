import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

from dataflow.operators.text_pt import PerplexitySampleEvaluator


@pytest.mark.cpu
def test_perplexity_without_a_padding_token(tmp_path):
    # Build a tiny GPT-2 locally with its usual lack of a pad token.
    (tmp_path / "vocab.json").write_text('{"<|endoftext|>": 0, "a": 1, "b": 2}')
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = GPT2Tokenizer.from_pretrained(
        tmp_path, model_max_length=16, local_files_only=True
    )
    tokenizer.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=3,
                n_positions=16,
                n_embd=8,
                n_layer=1,
                n_head=1,
                bos_token_id=0,
                eos_token_id=0,
            )
        ).eval()
    model.save_pretrained(tmp_path)

    evaluator = PerplexitySampleEvaluator(model_name=str(tmp_path), device="cpu")
    assert evaluator.tokenizer.pad_token_id is None
    ids = torch.tensor([[1, 2, 1, 2]])
    with torch.no_grad():
        logits = model(ids).logits[0, :-1]
        expected = torch.nn.functional.cross_entropy(logits, ids[0, 1:]).exp().item()
    assert evaluator.calculate_perplexity("abab") == pytest.approx(expected)
