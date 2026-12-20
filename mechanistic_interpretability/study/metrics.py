"""Metrics that compare clean and quantised representations.

All functions take ``(n_tokens, dim)`` tensors whose rows are aligned: row i of
the clean and quantised inputs come from the same token in the same context.
Computations run in float64 for stability.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _f64(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(torch.float64)


def _centre(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=0, keepdim=True)


def relative_error(clean: torch.Tensor, other: torch.Tensor) -> float:
    """||other - clean||_F / ||clean||_F."""
    c, o = _f64(clean), _f64(other)
    return float((o - c).norm() / c.norm().clamp(min=1e-300))


def mean_cosine(clean: torch.Tensor, other: torch.Tensor) -> float:
    """Mean per-token cosine similarity."""
    return float(F.cosine_similarity(_f64(clean), _f64(other), dim=-1).mean())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA (Kornblith et al., 2019) in its feature-space form.

    CKA = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F), which equals the
    kernel form with linear kernels but costs O(n d^2) instead of O(n^2 d), so
    it can use every token. Invariant to orthogonal maps and isotropic scaling.
    """
    xc, yc = _centre(_f64(x)), _centre(_f64(y))
    cross = (yc.T @ xc).norm() ** 2
    denom = (xc.T @ xc).norm() * (yc.T @ yc).norm()
    return float(cross / denom.clamp(min=1e-300))


def top_principal_directions(x: torch.Tensor, k: int) -> torch.Tensor:
    """Orthonormal basis (dim, k) of the top-k principal subspace of ``x``."""
    xc = _centre(_f64(x))
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    return vh[:k].T


def principal_angle_cosines(x: torch.Tensor, y: torch.Tensor, k: int = 32) -> torch.Tensor:
    """Cosines of the principal angles between the top-k PCA subspaces.

    1.0 means a direction is shared exactly; 0.0 means it is orthogonal.
    """
    vx = top_principal_directions(x, k)
    vy = top_principal_directions(y, k)
    return torch.linalg.svdvals(vx.T @ vy).clamp(0.0, 1.0)


def subspace_similarity(x: torch.Tensor, y: torch.Tensor, k: int = 32) -> float:
    """Mean principal-angle cosine of the top-k PCA subspaces."""
    return float(principal_angle_cosines(x, y, k).mean())


def variance_explained(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """1 - SSE / total variance, with variance taken per dimension around its mean.

    This is the usual SAE "fraction of variance explained". (The original
    notebook divided by the variance of the flattened tensor, which also counts
    differences between dimension means and reads slightly higher.)
    """
    xf, hf = _f64(x), _f64(x_hat)
    sse = ((xf - hf) ** 2).sum()
    sst = ((xf - xf.mean(dim=0, keepdim=True)) ** 2).sum()
    return float(1.0 - sse / sst.clamp(min=1e-300))


def active_set_jaccard(f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
    """Per-token Jaccard overlap of the SAE features that fire (value > 0).

    Returns a tensor of shape (n_tokens,). Two empty sets count as identical.
    """
    a, b = f_a > 0, f_b > 0
    inter = (a & b).sum(dim=-1).to(torch.float64)
    union = (a | b).sum(dim=-1).to(torch.float64)
    out = torch.ones_like(inter)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def per_feature_correlation(f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of each feature's activation across tokens.

    Returns shape (n_features,). Features that are constant in either input
    (e.g. never fire) get NaN; callers should mask them out.
    """
    a, b = _centre(_f64(f_a)), _centre(_f64(f_b))
    num = (a * b).sum(dim=0)
    den = a.norm(dim=0) * b.norm(dim=0)
    corr = torch.full_like(num, float("nan"))
    ok = den > 0
    corr[ok] = num[ok] / den[ok]
    return corr


def firing_frequency(f: torch.Tensor) -> torch.Tensor:
    """Fraction of tokens on which each feature fires."""
    return (f > 0).to(torch.float64).mean(dim=0)


def token_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Per-token KL(P || Q) between next-token distributions, in nats.

    Inputs have shape (..., vocab); output has shape (...).
    """
    lp = F.log_softmax(_f64(logits_p), dim=-1)
    lq = F.log_softmax(_f64(logits_q), dim=-1)
    return (lp.exp() * (lp - lq)).sum(dim=-1)


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Spearman rank correlation (average ranks for ties are not needed here:
    inputs are continuous; ties fall back to first-occurrence order)."""
    x, y = _f64(x).flatten(), _f64(y).flatten()
    keep = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[keep], y[keep]
    if x.numel() < 3:
        return float("nan")
    rx = torch.empty_like(x)
    ry = torch.empty_like(y)
    rx[x.argsort()] = torch.arange(x.numel(), dtype=torch.float64)
    ry[y.argsort()] = torch.arange(y.numel(), dtype=torch.float64)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp(min=1e-300))
