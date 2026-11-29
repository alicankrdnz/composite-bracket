"""Gün 4: ayrık (DMO) mod, sıcaklık continuation, referans laminatlar."""
import math

import numpy as np
import torch

from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY, LaminateConfig, NetworkConfig, OptimConfig
from cfao.materials import invariants, qbar
from cfao.mesh import make_cantilever
from cfao.network import CFAONet
from cfao.optimize import DesignEvaluator, optimize, quasi_isotropic_q, schedule
from cfao.postprocess import principal_alignment, reanalyze, sharpen

D = torch.float64


def test_softmax_weights_and_temperature():
    net = CFAONet(3, NetworkConfig(n_freq=8, hidden=16, depth=2), 0.3, "discrete", 4)
    x = 2 * torch.rand(200, 2, dtype=D) - 1
    with torch.no_grad():
        for prm in net.angle_head.parameters():
            prm.add_(torch.randn_like(prm))
        _, a1 = net(x, 1.0)
        _, a2 = net(x, 0.05)
    for a in (a1, a2):
        assert a["w"].shape == (200, 3, 4)
        assert torch.allclose(a["w"].sum(-1), torch.ones(200, 3, dtype=D))
    assert a2["w"].max(-1).values.mean() > a1["w"].max(-1).values.mean()
    assert torch.equal(a1["w"].argmax(-1), a2["w"].argmax(-1))


def test_dmo_onehot_reproduces_candidate_and_penalizes_mixtures():
    prob = make_cantilever(2, 1, 2.0, 1.0, 1.0, n_load_nodes=1)
    lam = LaminateConfig(n_max=1)
    ev = DesignEvaluator(prob, CFRP_T300_5208, lam, "discrete")
    rho = torch.ones(2, 1, dtype=D)
    for i, a in enumerate(lam.discrete_angles_deg):
        w = torch.zeros(2, 1, 4, dtype=D); w[..., i] = 1.0
        assert torch.allclose(ev.layer_qbar(rho, {"w": w}, p_w=3.0)[0, 0], qbar(CFRP_T300_5208, math.radians(a)))
    w = torch.full((2, 1, 4), 0.25, dtype=D)
    lin = ev.layer_qbar(rho, {"w": w}, p_w=1.0)
    pen = ev.layer_qbar(rho, {"w": w}, p_w=3.0)
    assert torch.allclose(pen, lin * 4 * 0.25 ** 3)


def test_quasi_isotropic_equals_average_of_candidates():
    """[0/45/−45/90] laminat ortalaması ≡ Q_QI ve Q_QI dönmeyle değişmez (izotropik)."""
    for mat in (CFRP_T300_5208, GFRP_EGLASS_EPOXY):
        avg = qbar(mat, torch.tensor([0, 45, -45, 90], dtype=D) * math.pi / 180).mean(0)
        Qqi = quasi_isotropic_q(invariants(mat))
        assert torch.allclose(avg, Qqi, rtol=1e-12)
        assert math.isclose(Qqi[2, 2], 0.5 * (Qqi[0, 0] - Qqi[0, 1]), rel_tol=1e-12)


def test_schedule():
    opt = OptimConfig(p_start=1, p_end=3, p_step=0.5, p_every=10, t_start=1.0, t_end=0.05, t_iters=100)
    assert schedule(opt, 0) == (1.0, 1.0)
    assert schedule(opt, 25)[0] == 2.0 and schedule(opt, 1000)[0] == 3.0
    assert math.isclose(schedule(opt, 100)[1], 0.05) and math.isclose(schedule(opt, 500)[1], 0.05)
    assert math.isclose(schedule(opt, 50)[1], math.sqrt(0.05))


def test_sharpen_discrete_onehot():
    w = torch.tensor([[[0.1, 0.6, 0.2, 0.1]]], dtype=D)
    rho = torch.tensor([[0.7]], dtype=D)
    rb, ab = sharpen(rho, {"w": w})
    assert rb.item() == 1.0 and torch.equal(ab["w"], torch.tensor([[[0.0, 1.0, 0.0, 0.0]]], dtype=D))


def test_short_discrete_optimization():
    """Kabul: ayrık mod yakınsar, her dolu katmanda tek açı seçilir, kütle %1 içinde."""
    prob = make_cantilever(48, 24, 80.0, 40.0, 100.0)
    opt = OptimConfig(n_iter=220, mass_fraction=0.25, angle_mode="discrete", t_iters=150)
    res = optimize(prob, CFRP_T300_5208, LaminateConfig(n_max=2), NetworkConfig(), opt, verbose=False)
    rep = reanalyze(res)
    assert res.history.angle_gray[-1] < 0.05
    assert abs(rep.mass_gray / rep.target_mass - 1) < 0.01
    assert abs(rep.compliance_sharp / rep.compliance_gray - 1) < 0.05
    assert principal_alignment(res, rep.rho_sharp, rep.u_sharp, rep.ang_sharp) < 12.0


def test_reference_modes_run():
    prob = make_cantilever(24, 12, 80.0, 40.0, 100.0)
    for mode in ("fixed0", "qi"):
        opt = OptimConfig(n_iter=60, mass_fraction=0.25, angle_mode=mode, p_every=10)
        res = optimize(prob, GFRP_EGLASS_EPOXY, LaminateConfig(n_max=2), NetworkConfig(), opt, verbose=False)
        assert res.ang == {}
        assert np.isfinite(reanalyze(res).compliance_sharp)


def test_frozen_angle_phase_keeps_angles_and_warm_starts():
    """Gün 7 iki aşamalı mod: fixed_ang verilince açılar değişmez, init_net ağı kopyalanır."""
    from cfao.config import frozen_angle_configs
    prob = make_cantilever(12, 6, 12.0, 6.0, 1.0, n_load_nodes=1)
    lam = LaminateConfig(n_max=2)
    ncfg = NetworkConfig(n_freq=8, hidden=16, depth=2)
    opt = OptimConfig(n_iter=15, angle_mode="discrete", mass_mode="projection", t_iters=10)
    res1 = optimize(prob, CFRP_T300_5208, lam, ncfg, opt, verbose=False)
    w0 = {k: v.clone() for k, v in res1.net.state_dict().items()}
    _, ang_fixed = sharpen(res1.rho, res1.ang)

    opt2 = OptimConfig(n_iter=10, angle_mode="discrete", mass_mode="projection", p_start=3.0, t_iters=0)
    zero = OptimConfig(**{**opt2.__dict__, "n_iter": 1, "lr": 0.0})
    r0 = optimize(prob, CFRP_T300_5208, lam, ncfg, zero, verbose=False, init_net=res1.net, fixed_ang=ang_fixed)
    assert torch.allclose(r0.rho, res1.rho, atol=1e-12)
    res2 = optimize(prob, CFRP_T300_5208, lam, ncfg, opt2, verbose=False, init_net=res1.net, fixed_ang=ang_fixed)
    assert torch.equal(res2.ang["w"], ang_fixed["w"])
    assert not torch.allclose(res2.rho, res1.rho)
    assert all(torch.equal(v, res1.net.state_dict()[k]) for k, v in w0.items())
    c1, c2 = frozen_angle_configs("cfrp")
    assert c2.optim.p_start == c2.optim.p_end and c2.stress.start_iter == 0
    assert c2.optim.lr == c1.optim.lr * c1.stress.lr_factor
