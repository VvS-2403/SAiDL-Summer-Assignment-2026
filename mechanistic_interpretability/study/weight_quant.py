"""Round-to-nearest (RTN) fake quantisation of transformer weights.

Weights are quantised to a symmetric signed integer grid and immediately
dequantised back to float32 ("fake quantisation"), so the model runs with the
exact values an N-bit deployment would see, without custom kernels.

Scope (standard weight-only quantisation):
  * every Linear / HF ``Conv1D`` weight inside the selected transformer blocks
    (attention qkv and output projections, both MLP matrices);
  * biases, LayerNorms, token/position embeddings and the tied LM head stay in
    float32.

GPT-2's ``Conv1D`` stores its weight as ``(in_features, out_features)``, the
transpose of ``nn.Linear``. Per-channel scales must be taken per *output*
channel, so the channel axis differs between the two layer types; getting this
wrong silently quantises per input channel instead.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
from torch import nn

try:  # transformers >= 4.x
    from transformers.pytorch_utils import Conv1D
except ImportError:  # pragma: no cover - very old transformers
    from transformers.modeling_utils import Conv1D

GRANULARITIES = ("per_channel", "per_tensor")


def qmax_for_bits(bits: int) -> int:
    """Largest magnitude on a symmetric signed grid: levels are -qmax..qmax."""
    if bits < 2:
        raise ValueError("bits must be >= 2")
    return 2 ** (bits - 1) - 1


def fake_quant_symmetric(
    w: torch.Tensor, bits: int, granularity: str = "per_channel", channel_dim: int = 0
) -> torch.Tensor:
    """Symmetric RTN fake quantisation of ``w``.

    Args:
        w: weight tensor (2-D for the layers used here).
        bits: target bit-width. ``bits >= 16`` returns ``w`` unchanged.
        granularity: ``"per_channel"`` (one scale per index of ``channel_dim``)
            or ``"per_tensor"`` (one scale for the whole tensor).
        channel_dim: the output-channel axis of ``w``.

    Returns:
        A float tensor with the same shape and dtype as ``w`` whose values lie
        on the grid ``scale * {-qmax, ..., qmax}``.
    """
    if bits >= 16:
        return w.clone()
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    qmax = qmax_for_bits(bits)
    wf = w.detach().float()
    if granularity == "per_tensor":
        absmax = wf.abs().max()
    else:
        reduce_dims = [d for d in range(wf.dim()) if d != channel_dim % wf.dim()]
        absmax = wf.abs().amax(dim=reduce_dims, keepdim=True)
    scale = (absmax / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(wf / scale), -qmax, qmax)
    return (q * scale).to(w.dtype)


def output_channel_dim(module: nn.Module) -> int:
    """Axis of ``module.weight`` that indexes output channels."""
    if isinstance(module, Conv1D):
        return 1  # weight is (in_features, out_features)
    if isinstance(module, nn.Linear):
        return 0  # weight is (out_features, in_features)
    raise TypeError(f"unsupported module type {type(module).__name__}")


@dataclass
class QuantReport:
    bits: int
    granularity: str
    blocks: list[int]
    n_tensors: int = 0
    n_params: int = 0
    # Relative Frobenius error ||W_q - W|| / ||W|| averaged over tensors.
    mean_rel_weight_error: float = 0.0
    per_tensor_rel_error: dict[str, float] = field(default_factory=dict)


def quantisable_modules(model: nn.Module, blocks: list[int] | None = None):
    """Yield ``(name, module)`` for every Linear/Conv1D inside the chosen blocks.

    Works for GPT-2-style models exposing ``model.transformer.h``.
    """
    layers = model.transformer.h
    chosen = range(len(layers)) if blocks is None else blocks
    for i in chosen:
        for name, module in layers[i].named_modules():
            if isinstance(module, (Conv1D, nn.Linear)):
                yield f"transformer.h.{i}.{name}", module


def quantise_model(
    model: nn.Module,
    bits: int,
    granularity: str = "per_channel",
    blocks: list[int] | None = None,
) -> tuple[nn.Module, QuantReport]:
    """Return a fake-quantised deep copy of ``model`` (the input is untouched)."""
    n_blocks = len(model.transformer.h)
    block_list = list(range(n_blocks)) if blocks is None else sorted(blocks)
    report = QuantReport(bits=bits, granularity=granularity, blocks=block_list)
    qmodel = copy.deepcopy(model)
    if bits >= 16:
        return qmodel, report
    errors = []
    with torch.no_grad():
        for name, module in quantisable_modules(qmodel, block_list):
            w = module.weight
            wq = fake_quant_symmetric(w, bits, granularity, output_channel_dim(module))
            rel = float((wq - w).norm() / w.norm().clamp(min=1e-12))
            report.per_tensor_rel_error[name] = rel
            errors.append(rel)
            report.n_tensors += 1
            report.n_params += w.numel()
            w.copy_(wq)
    report.mean_rel_weight_error = float(sum(errors) / max(1, len(errors)))
    return qmodel, report
