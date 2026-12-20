import math

import pytest
import torch

from mechanistic_interpretability.study import metrics as M


@pytest.fixture
def data():
    torch.manual_seed(0)
    # Anisotropic data so the PCA subspace is well defined.
    scales = torch.linspace(5.0, 0.1, 24)
    return torch.randn(2000, 24) * scales


def random_orthogonal(d: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    return q


def test_cka_identity_and_invariances(data):
    assert M.linear_cka(data, data) == pytest.approx(1.0, abs=1e-9)
    rot = data @ random_orthogonal(24)
    assert M.linear_cka(data, rot) == pytest.approx(1.0, abs=1e-9)
    assert M.linear_cka(data, 3.7 * data) == pytest.approx(1.0, abs=1e-9)


def test_cka_low_for_unrelated_data(data):
    other = torch.randn_like(data)
    assert M.linear_cka(data, other) < 0.1


def test_cka_matches_kernel_form(data):
    x, y = data[:300], data[:300] + 0.5 * torch.randn(300, 24)
    xc = (x - x.mean(0)).double()
    yc = (y - y.mean(0)).double()
    kx, ky = xc @ xc.T, yc @ yc.T
    kernel = (kx * ky).sum() / (kx.norm() * ky.norm())
    assert M.linear_cka(x, y) == pytest.approx(float(kernel), rel=1e-9)


def test_subspace_similarity_rotation_detection(data):
    # Same data: identical subspace.
    assert M.subspace_similarity(data, data, k=4) == pytest.approx(1.0, abs=1e-9)
    # A rotation keeps CKA at 1 but moves the principal subspace.
    rot = data @ random_orthogonal(24, seed=7)
    assert M.linear_cka(data, rot) == pytest.approx(1.0, abs=1e-9)
    assert M.subspace_similarity(data, rot, k=4) < 0.9


def test_principal_angles_orthogonal_subspaces():
    torch.manual_seed(0)
    a = torch.zeros(500, 6)
    b = torch.zeros(500, 6)
    a[:, :2] = torch.randn(500, 2) * torch.tensor([3.0, 2.0])
    b[:, 2:4] = torch.randn(500, 2) * torch.tensor([3.0, 2.0])
    cos = M.principal_angle_cosines(a, b, k=2)
    assert torch.all(cos < 1e-6)


def test_variance_explained_bounds(data):
    assert M.variance_explained(data, data) == pytest.approx(1.0)
    mean_only = data.mean(0, keepdim=True).expand_as(data)
    assert M.variance_explained(data, mean_only) == pytest.approx(0.0, abs=1e-9)


def test_active_set_jaccard():
    a = torch.tensor([[1.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    b = torch.tensor([[3.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    j = M.active_set_jaccard(a, b)
    assert j[0].item() == pytest.approx(1 / 3)
    assert j[1].item() == 1.0  # both empty
    assert torch.all(M.active_set_jaccard(a, a) == 1.0)


def test_per_feature_correlation_and_dead_features():
    torch.manual_seed(0)
    f = torch.relu(torch.randn(1000, 5))
    f[:, 4] = 0.0  # dead feature
    g = f.clone()
    g[:, 1] = torch.relu(torch.randn(1000))  # unrelated
    corr = M.per_feature_correlation(f, g)
    assert corr[0].item() == pytest.approx(1.0)
    assert abs(corr[1].item()) < 0.1
    assert math.isnan(corr[4].item())


def test_token_kl():
    torch.manual_seed(0)
    logits = torch.randn(10, 7)
    assert torch.allclose(M.token_kl(logits, logits), torch.zeros(10, dtype=torch.float64), atol=1e-12)
    kl = M.token_kl(logits, logits + torch.randn(10, 7))
    assert torch.all(kl > 0)


def test_spearman():
    x = torch.arange(100.0)
    assert M.spearman(x, x**3) == pytest.approx(1.0)
    assert M.spearman(x, -x) == pytest.approx(-1.0)
