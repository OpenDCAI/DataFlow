import pytest
import torch


@pytest.mark.cpu
def test_qurating_modeling_imports_and_repeats_kv_heads():
    from dataflow.operators.text_pt.eval.Qurating.modeling.modeling_flash_llama import repeat_kv

    hidden_states = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)

    repeated = repeat_kv(hidden_states, 2)

    assert repeated.shape == (2, 3, 8, 5)
    assert torch.equal(repeated[:, :, 0::2], hidden_states)
    assert torch.equal(repeated[:, :, 1::2], hidden_states)
    assert repeat_kv(hidden_states, 1) is hidden_states
