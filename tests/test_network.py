"""Gün 3: NN parametrizasyonu ve kısa optimizasyon kabul testleri."""
import numpy as np
import torch

from cfao.config import CFRP_T300_5208, LaminateConfig, NetworkConfig, OptimConfig
from cfao.mesh import make_cantilever
from cfao.network import CFAONet, angle_from_cs, initial_layer_bias, normalized_coords
from cfao.optimize import DesignEvaluator, optimize
from cfao.postprocess import principal_alignment, reanalyze

D = torch.float64


def make_net(K=4, frac=0.3, seed=0):
    return CFAONet(K, NetworkConfig(seed=seed, n_freq=16, hidden=16, depth=2), frac)


def test_layer_ordering_and_unit_angles():
    net = make_net()
    x = 2 * torch.rand(500, 2, dtype=D) - 1
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p))
        rho, ang = net(x)
    c, s = ang["c"], ang["s"]
    assert torch.all((rho >= 0) & (rho <= 1))
    assert torch.all(rho[:, 1:] <= rho[:, :-1] + 1e-15)
    assert torch.allclose(c * c + s * s, torch.ones_like(c), atol=1e-10)
    th = angle_from_cs(c, s)
    assert torch.allclose(torch.cos(2 * th), c, atol=1e-10)


def test_initial_density_matches_target_fraction():
    for K, f in [(1, 0.4), (4, 0.15), (8, 0.6)]:
        b = initial_layer_bias(K, f)
        s0 = 1 / (1 + np.exp(-b))
        assert abs(np.mean([s0 ** k for k in range(1, K + 1)]) - f) < 1e-10
    net = make_net(frac=0.3)
    x = 2 * torch.rand(400, 2, dtype=D) - 1
    with torch.no_grad():
        rho, _ = net(x)
    assert abs(rho.mean().item() - 0.3) < 0.02


def test_seed_reproducible():
    x = 2 * torch.rand(50, 2, dtype=D) - 1
    a, b = make_net(seed=3)(x)[0], make_net(seed=3)(x)[0]
    assert torch.equal(a, b)


def test_coords_normalized():
    xy = normalized_coords(np.array([[0.0, 0.0], [80.0, 40.0], [40.0, 20.0]]), 80.0, 40.0)
    assert torch.allclose(xy, torch.tensor([[-1, -0.5], [1, 0.5], [0, 0]], dtype=D))


def test_gradcheck_network_to_compliance():
    """NN ağırlıkları → ρ, θ → c zinciri (son katman parametreleri üzerinde gradcheck)."""
    prob = make_cantilever(4, 2, 4.0, 2.0, 1.0, n_load_nodes=1)
    ev = DesignEvaluator(prob, CFRP_T300_5208, LaminateConfig(n_max=2, t_ply=1.0))
    net = make_net(K=2, frac=0.6)
    x = normalized_coords(prob.mesh.elem_centers, 4.0, 2.0)
    scale = CFRP_T300_5208.E1
    W_rho = net.rho_head.weight.detach().clone().requires_grad_(True)
    W_ang = net.angle_head.weight.detach().clone().requires_grad_(True)

    def c_of(W_rho, W_ang):
        h = net.trunk(net.features(x))
        rho = torch.cumprod(torch.sigmoid(h @ W_rho.T + net.rho_head.bias), -1)
        ab = (h @ W_ang.T + net.angle_head.bias).view(-1, 2, 2)
        n = torch.sqrt((ab * ab).sum(-1) + 1e-12)
        comp, _ = ev.compliance(rho, {"c": ab[..., 0] / n, "s": ab[..., 1] / n}, 3.0)
        return scale * comp

    assert torch.autograd.gradcheck(c_of, (W_rho, W_ang), eps=1e-4, atol=1e-6, rtol=1e-5)


def test_short_optimization_cantilever():
    """Kabul: kütle %1 içinde, ikili tasarım, compliance azalır, fiberler asal gerilmeyle hizalı."""
    prob = make_cantilever(48, 24, 80.0, 40.0, 100.0)
    lam = LaminateConfig(n_max=2)
    opt = OptimConfig(n_iter=200, mass_fraction=0.25, angle_mode="continuous")
    res = optimize(prob, CFRP_T300_5208, lam, NetworkConfig(), opt, verbose=False)
    rep = reanalyze(res)
    assert abs(rep.mass_gray / rep.target_mass - 1) < 0.01
    assert abs(rep.mass_sharp / rep.target_mass - 1) < 0.02
    assert res.history.gray[-1] < 0.05
    assert abs(rep.compliance_sharp / rep.compliance_gray - 1) < 0.05
    assert rep.compliance_sharp < 0.5 * res.history.compliance[0]
    assert principal_alignment(res, rep.rho_sharp, rep.u_sharp) < 5.0
