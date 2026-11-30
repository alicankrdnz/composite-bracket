"""NN'siz referans parametrizasyon: filtre özellikleri, gradyan ve kısa optimizasyon."""
from dataclasses import replace

import numpy as np
import torch

from cfao.config import GeometryConfig, LaminateConfig, MATERIALS, direct_config
from cfao.direct import DirectField, density_filter
from cfao.mesh import make_lbracket
from cfao.optimize import DesignEvaluator, optimize

SMALL = GeometryConfig(width=10.0, height=10.0, cutout_w=6.0, cutout_h=6.0, nelx=10, nely=10,
                       load_total=10.0, n_load_nodes=2)


def test_filter_rows_are_convex_weights_over_active_elements():
    prob = make_lbracket(SMALL)
    H = density_filter(prob, 2.5).to_dense().numpy()
    passive = np.asarray(prob.passive)
    assert np.all(H >= 0)
    assert np.allclose(H.sum(1), 1.0)
    assert np.all(H[~passive][:, passive] == 0)
    assert np.allclose(H[passive][:, passive], np.eye(passive.sum()))
    assert H[~passive][:, ~passive].astype(bool).sum(1).min() > 1


def test_filter_keeps_layer_order():
    prob = make_lbracket(SMALL)
    f = DirectField(prob, 4, 0.3, "continuous", radius=2.5, seed=3)
    rho, _ = f()
    assert torch.all(rho[:, 1:] <= rho[:, :-1] + 1e-15)


def test_direct_compliance_gradcheck():
    prob = make_lbracket(SMALL)
    lam = LaminateConfig(rho_min=1e-3)
    ev = DesignEvaluator(prob, MATERIALS["cfrp"], lam, "continuous")
    f = DirectField(prob, lam.n_max, 0.4, "continuous", radius=2.5, seed=1)
    ab = f.angle.detach().clone()

    def c_of(z, ab):
        f.z.data, f.angle.data = z, ab
        rho = f.smooth(torch.cumprod(torch.sigmoid(z), dim=-1))
        abf = f.smooth(ab)
        n = torch.sqrt((abf * abf).sum(-1) + 1e-12)
        return ev.compliance(rho, {"c": abf[..., 0] / n, "s": abf[..., 1] / n}, 3.0)[0]

    z = f.z.detach().clone().requires_grad_(True)
    ab.requires_grad_(True)
    assert torch.autograd.gradcheck(c_of, (z, ab), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_direct_optimization_decreases_compliance_and_meets_mass():
    cfg = direct_config("cfrp")
    cfg.geometry = replace(SMALL)
    cfg.optim.n_iter = 120
    res = optimize(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, cfg.network, cfg.optim,
                   verbose=False)
    h = res.history
    assert h.compliance[-1] < 0.5 * h.compliance[0]
    assert abs(h.mass_ratio[-1] - 1.0) < 0.02


def test_heaviside_projection_keeps_order_and_sharpens():
    prob = make_lbracket(SMALL)
    f = DirectField(prob, 4, 0.3, "continuous", radius=2.5, seed=3)
    with torch.no_grad():
        f.z.mul_(4.0)
        r0, _ = f()
        f.beta = 16.0
        r1, _ = f()
    assert torch.all(r1[:, 1:] <= r1[:, :-1] + 1e-15)
    gray = lambda r: (4 * r * (1 - r)).mean().item()
    assert gray(r1) < gray(r0)
    assert torch.allclose(((r0 > 0.5) == (r1 > 0.5)).double().mean(), torch.tensor(1.0, dtype=r0.dtype))


def test_convergence_waits_for_full_heaviside_beta():
    """Erken durdurma β = beta_max olmadan devreye girmemeli (p = p_end'e ulaşmak yetmez)."""
    from cfao.config import OptimConfig
    from cfao.optimize import beta_at, continuation_done
    opt = OptimConfig(beta_max=16.0, beta_start=100, beta_every=40)
    assert beta_at(opt, 99) == 0.0 and beta_at(opt, 100) == 1.0 and beta_at(opt, 259) == 8.0
    assert beta_at(opt, 260) == 16.0 and beta_at(opt, 1000) == 16.0
    assert not continuation_done(opt, 150)       # p = 3 ama β = 2
    assert not continuation_done(opt, 259)
    assert continuation_done(opt, 260)
    assert continuation_done(OptimConfig(), 100)  # β kapalıyken eski davranış (p = 3 yeterli)
