"""Gün 5: katman gerilmeleri, Tsai-Wu, güç oranı, P-norm ve gradyanlar."""
import math

import numpy as np
import pytest
import torch

from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY, LaminateConfig
from cfao.failure import (layer_stress, p_norm, strain_to_material, strength_ratio_index,
                          tsai_wu_coefficients, tsai_wu_index)
from cfao.materials import qbar, reduced_stiffness, stress_transform
from cfao.mesh import make_cantilever
from cfao.optimize import DesignEvaluator

D = torch.float64
MATS = [CFRP_T300_5208, GFRP_EGLASS_EPOXY]


def test_strain_transform_matches_classical():
    """(c, s) formülü ≡ R T R⁻¹ ε ve σ_12 = Q ε_12 ≡ T (Q̄ ε_xy)."""
    g = torch.Generator().manual_seed(0)
    eps = torch.randn(20, 3, generator=g, dtype=D) * 1e-3
    theta = torch.rand(20, 2, generator=g, dtype=D) * math.pi
    e12 = strain_to_material(eps, torch.cos(2 * theta), torch.sin(2 * theta))
    R = torch.diag(torch.tensor([1.0, 1.0, 2.0], dtype=D))
    T = stress_transform(theta)
    ref = torch.einsum("ekij,ej->eki", R @ T @ torch.linalg.inv(R), eps)
    assert torch.allclose(e12, ref, atol=1e-15)
    for mat in MATS:
        s_mat = e12 @ reduced_stiffness(mat).T
        s_glob = torch.einsum("ekij,ej->eki", qbar(mat, theta), eps)
        assert torch.allclose(s_mat, torch.einsum("ekij,ekj->eki", T, s_glob), rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_tsai_wu_uniaxial_strengths(mat):
    """Tek eksenli yükte FI = 1 ve S = 1 tam olarak mukavemet değerlerinde."""
    F = tsai_wu_coefficients(mat)
    cases = [(mat.Xt, 0, 0), (-mat.Xc, 0, 0), (0, mat.Yt, 0), (0, -mat.Yc, 0), (0, 0, mat.S), (0, 0, -mat.S)]
    sig = torch.tensor(cases, dtype=D)
    assert torch.allclose(tsai_wu_index(sig, F), torch.ones(6, dtype=D), rtol=1e-12)
    assert torch.allclose(strength_ratio_index(sig, F), torch.ones(6, dtype=D), rtol=1e-12)


@pytest.mark.parametrize("mat", MATS, ids=lambda m: m.name)
def test_strength_ratio_properties(mat):
    """S homojen (1. derece), S ≥ 0 ve FI(σ/S) = 1 (σ/S kırılma yüzeyinde)."""
    F = tsai_wu_coefficients(mat)
    g = torch.Generator().manual_seed(1)
    sig = torch.randn(200, 3, generator=g, dtype=D) * torch.tensor([500.0, 50.0, 40.0], dtype=D)
    S = strength_ratio_index(sig, F)
    assert torch.all(S > 0)
    assert torch.allclose(strength_ratio_index(3.0 * sig, F), 3.0 * S, rtol=1e-10)
    assert torch.allclose(tsai_wu_index(sig / S[:, None], F), torch.ones(200, dtype=D), rtol=1e-9)
    FI = tsai_wu_index(sig, F)
    assert torch.equal(FI <= 1, S <= 1)


def test_p_norm_bounds_and_stability():
    S = torch.rand(1000, dtype=D) * 1e3
    for P in (2.0, 8.0, 12.0):
        G = p_norm(S, P)
        assert S.max() <= G <= 1000 ** (1 / P) * S.max()
        assert torch.isclose(G, (S ** P).sum() ** (1 / P), rtol=1e-12)
    assert torch.isfinite(p_norm(torch.full((10,), 1e200, dtype=D), 12.0))


def setup_small(mode="continuous", seed=0):
    prob = make_cantilever(4, 2, 4.0, 2.0, 400.0, n_load_nodes=1)
    ev = DesignEvaluator(prob, CFRP_T300_5208, LaminateConfig(n_max=2, t_ply=1.0), mode)
    g = torch.Generator().manual_seed(seed)
    rho = 0.3 + 0.6 * torch.rand(8, 2, generator=g, dtype=D)
    if mode == "continuous":
        th = math.pi * torch.rand(8, 2, generator=g, dtype=D)
        ang = {"c": torch.cos(2 * th), "s": torch.sin(2 * th)}
    else:
        ang = {"w": torch.softmax(torch.randn(8, 2, 4, generator=g, dtype=D), -1)}
    return ev, rho, ang


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_gradcheck_tsai_wu_pnorm(mode):
    """G_TW(ρ, açı) gradcheck: u'dan (adjoint) ve doğrudan ρ, açı bağımlılığından gelen terimler."""
    ev, rho, ang = setup_small(mode)
    F = tsai_wu_coefficients(ev.material)
    keys = list(ang)

    def G(rho, *angs):
        a = dict(zip(keys, angs))
        Ke, _ = ev.stiffness(rho, a, 3.0)
        u = ev.model.solve(Ke)
        return p_norm(strength_ratio_index(layer_stress(ev, u, rho, a, 0.5), F), 8.0)

    inputs = (rho.requires_grad_(True),) + tuple(ang[k].clone().requires_grad_(True) for k in keys)
    val = G(*inputs).item()
    assert 0.05 < val < 50
    assert torch.autograd.gradcheck(G, inputs, eps=1e-6, atol=1e-6, rtol=1e-5)


def test_qp_relaxation_vanishes_in_void():
    ev, rho, ang = setup_small()
    u = torch.randn(ev.problem.mesh.n_dof, dtype=D) * 1e-2
    rho = rho.clone()
    rho[3] = 0.0
    sig = layer_stress(ev, u, rho, ang, 0.5)
    assert torch.all(sig[3] == 0)
    full = layer_stress(ev, u, torch.ones_like(rho), ang, 0.5)
    assert torch.allclose(sig[0], rho[0, :, None] ** 0.5 * full[0])


def test_constraint_mask_excludes_load_zone():
    from cfao.config import GeometryConfig
    from cfao.failure import constraint_mask
    from cfao.mesh import make_lbracket
    prob = make_lbracket(GeometryConfig(nelx=50, nely=50))
    m0 = constraint_mask(prob, 0.0)
    m3 = constraint_mask(prob, 3.0)
    assert np.array_equal(m0, ~prob.passive)
    removed = m0 & ~m3
    assert 0 < removed.sum() < 20
    assert np.all(prob.mesh.elem_centers[removed, 0] > 90)


def test_constraint_activation_and_inequality_al():
    """start_iter öncesi kayba katkı yok; aktifken h ≪ 0 ise gradyan sıfır (eşitsizlik)."""
    from cfao.failure import TsaiWuConstraint
    from cfao.optimize import History
    ev, rho, ang = setup_small()
    rho.requires_grad_(True)
    Ke, _ = ev.stiffness(rho, ang, 3.0)
    u = ev.model.solve(Ke)

    tw = TsaiWuConstraint(ev.material, 0.5, 8.0, 10.0, 5, start_iter=10, ramp_iters=5)
    term = tw(ev, rho, ang, u, 3.0, 1.0, 0, History())
    assert term.item() == 0.0
    (g,) = torch.autograd.grad(term, rho, retain_graph=True)
    assert torch.all(g == 0)

    tw2 = TsaiWuConstraint(ev.material, 0.5, 8.0, 10.0, 5, safety_factor=1e-6)
    term = tw2(ev, rho, ang, u, 3.0, 1.0, 0, History())
    (g,) = torch.autograd.grad(term, rho, retain_graph=True)
    assert term.item() == 0.0 and torch.all(g == 0)

    tw3 = TsaiWuConstraint(ev.material, 0.5, 8.0, 10.0, 1, safety_factor=10.0)
    term = tw3(ev, rho, ang, u, 3.0, 1.0, 0, History())
    (g,) = torch.autograd.grad(term, rho)
    assert term.item() > 0 and g.abs().max() > 0 and tw3.lam > 0


def test_gradcheck_tsai_wu_discrete_index_interp():
    """S = ρ^q Σ_i w_i S(σ_i) yolu: adjoint + w + ρ türevleri."""
    from cfao.failure import layer_strength_ratio
    ev, rho, ang = setup_small("discrete")
    F = tsai_wu_coefficients(ev.material)

    def G(rho, w):
        Ke, _ = ev.stiffness(rho, {"w": w}, 3.0)
        u = ev.model.solve(Ke)
        return p_norm(layer_strength_ratio(ev, u, rho, {"w": w}, 0.5, F, "index"), 8.0)

    inputs = (rho.requires_grad_(True), ang["w"].clone().requires_grad_(True))
    assert 0.05 < G(*inputs).item() < 50
    assert torch.autograd.gradcheck(G, inputs, eps=1e-6, atol=1e-6, rtol=1e-5)


def test_dmo_interp_identical_for_one_hot_and_upper_bound_for_gray():
    """One-hot w: iki interpolasyon aynı. Gri w: index ≥ stress (Jensen, S konveks).
    ±45° yarı yarıya karışımı: saf kaymada τ12 katkıları birbirini götürür → "stress" çok iyimser.
    """
    from cfao.failure import layer_strength_ratio
    ev, rho, ang = setup_small("discrete")
    F = tsai_wu_coefficients(ev.material)
    g = torch.Generator().manual_seed(1)
    u = torch.randn(ev.problem.mesh.n_dof, generator=g, dtype=D) * 1e-2
    one_hot = {"w": torch.nn.functional.one_hot(ang["w"].argmax(-1), 4).to(D)}
    a = layer_strength_ratio(ev, u, rho, one_hot, 0.5, F, "index")
    b = layer_strength_ratio(ev, u, rho, one_hot, 0.5, F, "stress")
    assert torch.allclose(a, b, rtol=1e-13, atol=0)

    S_idx = layer_strength_ratio(ev, u, rho, ang, 0.5, F, "index")
    S_str = layer_strength_ratio(ev, u, rho, ang, 0.5, F, "stress")
    assert torch.all(S_idx >= S_str * (1 - 1e-12))

    eps = torch.tensor([[0.0, 0.0, 1e-3]], dtype=D)
    th = ev.cand_rad[1:3]
    sig_i = strain_to_material(eps, torch.cos(2 * th)[None], torch.sin(2 * th)[None]) @ reduced_stiffness(ev.material).T
    S_i = strength_ratio_index(sig_i, F)
    S_mix_stress = strength_ratio_index(sig_i.mean(1), F)
    assert torch.allclose(sig_i.mean(1), torch.zeros(1, 3, dtype=D), atol=1e-9)
    assert S_mix_stress.item() < 1e-6 < 0.05 < S_i.min().item()


def test_constraint_blocks_stop_until_active_and_satisfied():
    from cfao.failure import TsaiWuConstraint
    tw = TsaiWuConstraint(CFRP_T300_5208, 0.5, 8.0, 20.0, 20, start_iter=150, ramp_iters=50)
    assert not tw.allows_stop(300)
    tw.last_Gn = 0.9
    assert not tw.allows_stop(180)
    assert tw.allows_stop(200)
    tw.last_Gn = 1.5
    assert not tw.allows_stop(400)


def test_center_point_is_blind_to_inplane_bending_mode():
    """Q4 eğilme modu u_x ∝ ξη: merkezde ε = 0 (bu yüzden merkez okuma eğilmeyi görmez), Gauss noktalarında
    |ε_x| eşit ve sıfırdan farklı, işaretler η ile değişir."""
    ev, _, _ = setup_small()
    xi = torch.tensor([-1.0, 1.0, 1.0, -1.0], dtype=D)
    eta = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=D)
    ue = torch.zeros(8, dtype=D)
    ue[0::2] = xi * eta * 1e-3                       # yalnız x yer değiştirmesi
    assert torch.allclose(ev.basis.B_center @ ue, torch.zeros(3, dtype=D), atol=1e-15)
    ex = torch.stack([B @ ue for B in ev.basis.B_gauss])[:, 0]
    assert torch.all(ex.abs() > 1e-5) and torch.allclose(ex.abs(), ex.abs()[0].expand(4))
    from cfao.element import GAUSS_POINTS
    assert torch.all(torch.sign(ex) == torch.sign(GAUSS_POINTS[:, 1]))


def test_gauss_reading_sees_bending_stress_in_slender_beam():
    """Tek eleman kalınlıkta ince konsol, 0° CFRP: merkez nötr eksende (σ ≈ 0); Gauss noktaları eğilme
    gerilmesini görür. Kök elemanda σ_x(Gauss) ile kiriş kuramı M·y_g/I aynı mertebede olmalı."""
    from cfao.failure import strength_ratio_points
    L, H, P = 40.0, 1.0, 1.0
    prob = make_cantilever(40, 1, L, H, P, n_load_nodes=2)
    ev = DesignEvaluator(prob, CFRP_T300_5208, LaminateConfig(n_max=1, t_ply=1.0), "fixed0")
    rho = torch.ones(40, 1, dtype=D)
    _, u = ev.compliance(rho, {}, 1.0)
    F = tsai_wu_coefficients(ev.material)
    S_c = strength_ratio_points(ev, u, rho, {}, 1.0, F, points="center")[..., 0]
    S_g = strength_ratio_points(ev, u, rho, {}, 1.0, F, points="gauss").max(-1).values
    assert torch.all(S_g >= S_c - 1e-12)
    assert S_g.max() > 5 * S_c.max()
    sig_g = max(layer_stress(ev, u, rho, {}, 1.0, g)[0, 0, 0].abs().item() for g in range(4))
    x_g = 0.5 * (1 - 1 / math.sqrt(3))                # kök elemanın sol Gauss sütunu
    sig_beam = P * (L - x_g) * (H / (2 * math.sqrt(3))) / (H ** 3 / 12)
    assert 0.9 < sig_g / sig_beam < 1.05              # ölçülen 0.955 (2 eleman: 0.988, 4 eleman: 1.008)


def test_gradcheck_tsai_wu_pnorm_gauss_points():
    from cfao.failure import strength_ratio_points
    ev, rho, ang = setup_small("continuous")
    F = tsai_wu_coefficients(ev.material)

    def G(rho, c, s):
        a = {"c": c, "s": s}
        Ke, _ = ev.stiffness(rho, a, 3.0)
        u = ev.model.solve(Ke)
        return p_norm(strength_ratio_points(ev, u, rho, a, 0.5, F, points="gauss"), 8.0)

    inputs = (rho.requires_grad_(True), ang["c"].clone().requires_grad_(True), ang["s"].clone().requires_grad_(True))
    assert torch.autograd.gradcheck(G, inputs, eps=1e-6, atol=1e-6, rtol=1e-5)


def test_discrete_stress_uses_same_weight_power_as_stiffness():
    """Ayrık mod: gerilme karışımı rijitlikteki gibi w^p_w ile; p_w = 1 eski davranışla aynı."""
    from cfao.failure import element_strain
    ev, rho, ang = setup_small("discrete")
    u = torch.randn(ev.problem.mesh.n_dof, generator=torch.Generator().manual_seed(1), dtype=D) * 1e-3
    th = ev.cand_rad
    sig_i = strain_to_material(element_strain(ev, u), torch.cos(2 * th)[None], torch.sin(2 * th)[None]) \
        @ reduced_stiffness(ev.material).T
    for p_w in (1.0, 2.0):
        ref = rho[..., None] ** 0.5 * torch.einsum("eki,eia->eka", ang["w"] ** p_w, sig_i)
        assert torch.allclose(layer_stress(ev, u, rho, ang, 0.5, p_w=p_w), ref)


def test_failure_report_gauss_not_below_center():
    from cfao.failure import failure_report
    ev, rho, ang = setup_small("continuous")
    rb = (rho > 0.5).to(D)
    _, u = ev.compliance(rb, ang, 1.0)
    out, _ = failure_report(ev, rb, ang, u)
    assert out["nokta"] == "gauss" and out["S_max"] >= out["S_max_merkez"] - 1e-12
