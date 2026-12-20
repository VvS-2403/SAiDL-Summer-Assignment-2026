import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.pytorch_utils import Conv1D

from mechanistic_interpretability.study.weight_quant import (
    fake_quant_symmetric,
    output_channel_dim,
    qmax_for_bits,
    quantisable_modules,
    quantise_model,
)


def tiny_gpt2(n_layer: int = 3) -> GPT2LMHeadModel:
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=n_layer, n_head=2, n_embd=16, n_positions=32, vocab_size=50)
    return GPT2LMHeadModel(cfg).eval()


def test_high_bits_is_identity():
    w = torch.randn(8, 5)
    assert torch.equal(fake_quant_symmetric(w, 16), w)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_values_lie_on_symmetric_grid(bits):
    torch.manual_seed(1)
    w = torch.randn(6, 40)
    wq = fake_quant_symmetric(w, bits, "per_channel", channel_dim=0)
    qmax = qmax_for_bits(bits)
    for row, row_q in zip(w, wq):
        scale = row.abs().max() / qmax
        levels = row_q / scale
        assert torch.allclose(levels, levels.round(), atol=1e-4)
        assert levels.abs().max() <= qmax + 1e-4
        assert len(torch.unique(levels.round())) <= 2 * qmax + 1


def test_error_shrinks_with_more_bits():
    torch.manual_seed(2)
    w = torch.randn(32, 64)
    errs = [(fake_quant_symmetric(w, b) - w).norm().item() for b in (2, 3, 4, 6, 8)]
    assert all(a > b for a, b in zip(errs, errs[1:]))


def test_conv1d_scales_follow_output_channels():
    # Conv1D(nf=out, nx=in) stores weight as (in, out).
    layer = Conv1D(nf=4, nx=10)
    assert output_channel_dim(layer) == 1
    assert output_channel_dim(nn.Linear(10, 4)) == 0
    torch.manual_seed(3)
    w = torch.randn(10, 4) * 0.01
    w[:, 0] *= 1000.0  # one output channel with huge weights
    per_out = fake_quant_symmetric(w, 4, "per_channel", channel_dim=1)
    per_in = fake_quant_symmetric(w, 4, "per_channel", channel_dim=0)
    # Small output channels keep their resolution only with output-channel scales.
    small = slice(1, 4)
    err_out = (per_out[:, small] - w[:, small]).norm()
    err_in = (per_in[:, small] - w[:, small]).norm()
    assert err_out < 0.2 * err_in


def test_per_channel_beats_per_tensor_with_outlier_channel():
    torch.manual_seed(4)
    w = torch.randn(16, 32)
    w[0] *= 50.0
    pc = fake_quant_symmetric(w, 4, "per_channel", 0)
    pt = fake_quant_symmetric(w, 4, "per_tensor", 0)
    assert (pc - w)[1:].norm() < (pt - w)[1:].norm()


def test_quantise_model_touches_only_selected_blocks():
    model = tiny_gpt2(n_layer=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    qmodel, report = quantise_model(model, bits=3, blocks=[0, 1])
    # The input model is left untouched.
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k
    qsd = qmodel.state_dict()
    for k, v in before.items():
        changed = not torch.equal(qsd[k], v)
        in_selected = k.startswith(("transformer.h.0.", "transformer.h.1.")) and k.endswith(".weight")
        is_matrix = v.dim() == 2
        if in_selected and is_matrix:
            assert changed, f"{k} should be quantised"
        else:
            assert not changed, f"{k} should stay float"
    # 4 matrices per GPT-2 block: c_attn, attn.c_proj, c_fc, mlp.c_proj.
    assert report.n_tensors == 8
    assert 0 < report.mean_rel_weight_error < 1


def test_quantisable_modules_lists_all_block_matrices():
    model = tiny_gpt2(n_layer=2)
    names = [n for n, _ in quantisable_modules(model)]
    assert len(names) == 8
    assert all(n.startswith("transformer.h.") for n in names)
