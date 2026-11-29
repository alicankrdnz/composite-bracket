"""Malzeme modeli doğrulaması: Q, invaryantlar, Q̄(θ)."""
import math

import pytest
import torch

from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY, MPA_PER_GPA
from cfao.materials import (invariants, qbar, qbar_classical, qbar_from_cs,
                            reduced_stiffness, stress_transform)

MATS = [CFRP_T300_5208, GFRP_EGLASS_EPOXY]


def test_Q_matches_kaw_example():
    """Kaw Örnek 2.6 (grafit/epoksi): Q = [[181.8, 2.897, 0], [2.897, 10.35, 0], [0, 0, 7.17]] GPa."""
    Q = reduced_stiffness(CFRP_T300_5208) / MPA_PER_GPA
    ref = torch.tensor([[181.8, 2.897, 0.0], [2.897, 10.35, 0.0], [0.0, 0.0, 7.17]], dtype=Q.dtype)
    assert torch.allclose(Q, ref, rtol=2e-3, atol=1e-9)


def test_qbar_60deg_matches_kaw_example():
    """Kaw Örnek 2.7: θ = 60° için Q̄ (GPa), kitapta 4 anlamlı basamak."""
    Qb = qbar(CFRP_T300_5208, math.radians(60.0)) / MPA_PER_GPA
    ref = torch.tensor([[23.65, 32.46, 20.05],
                        [32.46, 109.4, 54.19],
                        [20.05, 54.19, 36.74]], dtype=Qb.dtype)
    assert torch.allclose(Qb, ref, rtol=2e-3)


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_invariant_formula_equals_classical_transform(mat):
    """Tsai-Pagano Q̄ ≡ T⁻¹ Q T⁻ᵀ, θ ∈ [−180°, 180°]."""
    theta = torch.linspace(-math.pi, math.pi, 73, dtype=torch.float64)
    Qi = qbar(mat, theta)
    Qc = qbar_classical(mat, theta)
    scale = reduced_stiffness(mat).abs().max()
    assert torch.allclose(Qi, Qc, rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_qbar_special_angles(mat):
    Q = reduced_stiffness(mat)
    assert torch.allclose(qbar(mat, 0.0), Q, atol=1e-9)
    Q90 = qbar(mat, math.pi / 2)
    assert math.isclose(Q90[0, 0], Q[1, 1], rel_tol=1e-12)
    assert math.isclose(Q90[1, 1], Q[0, 0], rel_tol=1e-12)
    assert abs(Q90[0, 2]) < 1e-9 and abs(Q90[1, 2]) < 1e-9
    assert torch.allclose(qbar(mat, 0.3), qbar(mat, 0.3 + math.pi), atol=1e-9)


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_engineering_moduli_recovered(mat):
    """S = Q⁻¹ → 1/S11 = E1 (θ=0), 1/S11 = E2 (θ=90°), 1/S66 = G12, −S12/S11 = ν12."""
    S0 = torch.linalg.inv(qbar(mat, 0.0))
    S90 = torch.linalg.inv(qbar(mat, math.pi / 2))
    assert math.isclose(1 / S0[0, 0], mat.E1, rel_tol=1e-12)
    assert math.isclose(1 / S90[0, 0], mat.E2, rel_tol=1e-12)
    assert math.isclose(1 / S0[2, 2], mat.G12, rel_tol=1e-12)
    assert math.isclose(-S0[0, 1] / S0[0, 0], mat.nu12, rel_tol=1e-12)


def test_anisotropy_ratios():
    """Hipotezdeki (RAPOR §5.2) E1/E2 oranları."""
    assert math.isclose(CFRP_T300_5208.E1 / CFRP_T300_5208.E2, 17.57, rel_tol=1e-3)
    assert math.isclose(GFRP_EGLASS_EPOXY.E1 / GFRP_EGLASS_EPOXY.E2, 4.667, rel_tol=1e-3)


def test_qbar_from_cs_gradient():
    """(c, s) yolu diferansiyellenebilir; gradcheck (float64)."""
    U = invariants(CFRP_T300_5208)
    scale = 1.0 / U[0]
    c = torch.tensor([0.3, -0.8], dtype=torch.float64, requires_grad=True)
    s = torch.tensor([0.5, 0.1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda c, s: scale * qbar_from_cs(U, c, s), (c, s))


def test_stress_transform_inverse_is_minus_theta():
    """T(θ)⁻¹ = T(−θ)."""
    T = stress_transform(0.7)
    assert torch.allclose(torch.linalg.inv(T), stress_transform(-0.7), atol=1e-14)
