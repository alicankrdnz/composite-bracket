"""Konsol kiriş (Euler-Bernoulli / Timoshenko) ve tek eksenli çekme doğrulaması."""
import math

import numpy as np
import pytest

from cfao.benchmarks import cantilever, tension_strip
from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY

MATS = [CFRP_T300_5208, GFRP_EGLASS_EPOXY]
MESHES = (2, 4, 8, 16)


@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 45.0, 90.0])
@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_uniaxial_tension_exact(mat, theta_deg):
    """Sabit gerilme hali Q4 ile tam: θ=0 → E1, θ=90 → E2, off-axis → S̄16 kayma bağlaşımı."""
    u, exact = tension_strip(mat, math.radians(theta_deg))
    assert np.abs(u - exact).max() < 1e-10 * np.abs(exact).max()


@pytest.mark.parametrize("theta_deg", [0.0, 90.0])
@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_cantilever_mesh_convergence(mat, theta_deg):
    res = [cantilever(mat, math.radians(theta_deg), n) for n in MESHES]
    d = np.array([r.delta_fe for r in res])

    assert np.all(np.diff(d) > 0)

    diffs = np.diff(d)
    order = np.log2(diffs[-2] / diffs[-1])
    assert 1.8 < order < 2.2, order

    d_ext = d[-1] + diffs[-1] / (2 ** order - 1)
    assert abs(res[-1].err_timo) < 5e-3
    assert abs(d_ext / res[-1].delta_timo - 1) < 2e-3


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_cantilever_90deg_behaves_with_E2(mat):
    """θ = 90° kiriş E2 ile davranır: δ(90)/δ(0) FE oranı ≈ Timoshenko oranı."""
    r0 = cantilever(mat, 0.0, 16)
    r90 = cantilever(mat, math.pi / 2, 16)
    fe_ratio = r90.delta_fe / r0.delta_fe
    th_ratio = r90.delta_timo / r0.delta_timo
    assert abs(fe_ratio / th_ratio - 1) < 5e-3
