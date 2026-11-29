"""Yük açısı ve koşullu ağ: φ = 0 eski yükle bit düzeyinde aynı, ağ φ'ye tepki verir, eğitim ilerler."""
from dataclasses import replace

import numpy as np
import torch

from cfao.config import ConditionalConfig, GeometryConfig, NetworkConfig, compliance_only_config
from cfao.conditional import cross_compliance, evaluate, optimize_conditional
from cfao.mesh import make_lbracket
from cfao.network import CFAONet, normalized_coords

SMALL = GeometryConfig(width=10.0, height=10.0, cutout_w=6.0, cutout_h=6.0, nelx=10, nely=10,
                       load_total=10.0, n_load_nodes=2)


def test_zero_load_angle_reproduces_original_load():
    geo = GeometryConfig()
    f = make_lbracket(geo).force
    nodes = make_lbracket(geo).load_nodes
    ref = np.zeros_like(f)
    ref[2 * nodes + 1] = -geo.load_total / len(nodes)
    assert np.array_equal(f, ref)


def test_load_angle_rotates_total_force():
    for phi in (-45.0, 30.0):
        geo = replace(GeometryConfig(), load_angle_deg=phi)
        f = make_lbracket(geo).force
        fx, fy = f[0::2].sum(), f[1::2].sum()
        assert np.isclose(np.hypot(fx, fy), geo.load_total)
        assert np.isclose(np.degrees(np.arctan2(fx, -fy)), phi)


def test_unconditional_network_unchanged_by_new_option():
    cfg = NetworkConfig(seed=5)
    a, b = CFAONet(4, cfg, 0.3), CFAONet(4, cfg, 0.3, conditional=False)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


def test_conditional_network_responds_to_load_angle():
    prob = make_lbracket(SMALL)
    x = normalized_coords(prob.mesh.elem_centers, 10.0, 10.0)
    net = CFAONet(4, NetworkConfig(), 0.3, conditional=True)
    with torch.no_grad():
        r1, a1 = net(x, phi=-1.0)
        r2, a2 = net(x, phi=1.0)
    assert not torch.allclose(r1, r2) and not torch.allclose(a1["c"], a2["c"])


def test_conditional_training_reduces_loss_and_holds_mass():
    cfg = compliance_only_config("cfrp", "continuous")
    cfg.geometry = replace(SMALL)
    cc = ConditionalConfig(phi_train_deg=(-45.0, 45.0), phi_test_deg=(0.0,), n_iter=80)
    net, M_star, hist, _ = optimize_conditional(cfg, cc, verbose=False)
    assert hist.compliance[-1] < 0.7 * hist.compliance[0]
    rho_b, ang_b, c, _, ev = evaluate(net, cfg, cc, 0.0, M_star)
    assert np.isfinite(c) and c > 0
    assert np.isclose(cross_compliance(rho_b, ang_b, cfg, 0.0), c)
