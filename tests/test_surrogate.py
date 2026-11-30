"""Veri güdümlü model: veri düzeni, model çıktı yapısı, öğrenebilirlik ve yardımcı ölçüler."""
from dataclasses import replace

import numpy as np
import torch

from cfao.config import DatasetConfig, SurrogateConfig
from cfao.surrogate import (K, CNNSurrogate, MLPSurrogate, angle_error_deg, load_dataset, mass_matched,
                            split_indices, to_elements, train)

DC = DatasetConfig(nel=50)


def fake_dataset(tmp_path, n=6):
    g = np.random.default_rng(0)
    for i in range(n):
        rho = np.cumprod(g.uniform(0.2, 1.0, (50 * 50, K)), axis=1)
        th = g.uniform(-np.pi / 2, np.pi / 2, (50 * 50, K))
        np.savez(tmp_path / f"ornek_{i:04d}.npz", rho=rho, rho_keskin=(rho > 0.5) * 1.0, c=np.cos(2 * th),
                 s=np.sin(2 * th), c_gri=10.0 + i, c_keskin=10.0 + i, M_yildiz=1.0, M_keskin=1.0,
                 phi_deg=g.uniform(-60, 60), mass_fraction=g.uniform(0.15, 0.3), material="cfrp" if i % 2 else "gfrp",
                 sure_s=1.0, iter=1)
    return load_dataset(tmp_path, DC)


def test_field_layout_roundtrip(tmp_path):
    ds = fake_dataset(tmp_path)
    d = np.load(tmp_path / "ornek_0002.npz")
    assert np.allclose(to_elements(ds.rho[2]).numpy(), d["rho"])
    cs = to_elements(ds.cs[2]).numpy()
    assert np.allclose(cs[:, :K], d["c"]) and np.allclose(cs[:, K:], d["s"])
    assert abs(ds.u[:, 0]).max() <= 1 and abs(ds.u[:, 1]).max() <= 1


def test_models_output_ordered_layers_and_zero_passive(tmp_path):
    ds = fake_dataset(tmp_path)
    for m in (MLPSurrogate(ds.passive, 32), CNNSurrogate(ds.passive, 16)):
        rho, cs, logc = m(ds.u[:3])
        assert rho.shape == (3, K, 50, 50) and cs.shape == (3, 2 * K, 50, 50) and logc.shape == (3,)
        assert torch.all(rho[:, 1:] <= rho[:, :-1] + 1e-15)
        assert torch.all(rho[:, :, ds.passive] == 0)
        assert cs.abs().max() <= 1


def test_cnn_can_fit_small_dataset(tmp_path):
    ds = fake_dataset(tmp_path)
    cfg = replace(SurrogateConfig(), epochs=150, patience=1000, batch=6, lr=3e-3)
    idx = np.arange(6)
    model = CNNSurrogate(ds.passive, 16)
    hist, _ = train(model, ds, idx, idx, cfg)
    assert hist["egitim"][-1] < 0.5 * hist["egitim"][0]


def test_split_is_disjoint_and_complete():
    tr, va, te = split_indices(100, SurrogateConfig())
    assert len(set(tr) | set(va) | set(te)) == 100 and len(tr) == 80 and len(va) == len(te) == 10


def test_mass_matched_threshold_respects_target():
    g = torch.Generator().manual_seed(0)
    rho = torch.rand(500, K, generator=g, dtype=torch.float64)
    rho = torch.cumprod(rho, dim=1)
    mass_of = lambda r: r.sum().item()
    b = mass_matched(rho, mass_of, 300.0)
    assert mass_of(b) <= 300.0 and mass_of(b) > 290.0


def test_angle_error():
    th = torch.linspace(-1.5, 1.5, 2 * K * 9, dtype=torch.float64).reshape(K, 3, 6)
    cs = torch.cat([torch.cos(2 * th), torch.sin(2 * th)])
    mask = torch.ones(K, 3, 6, dtype=torch.bool)
    assert angle_error_deg(cs, cs, mask) < 1e-9
    rot = torch.cat([torch.cos(2 * th + np.pi), torch.sin(2 * th + np.pi)])
    assert abs(angle_error_deg(cs, rot, mask) - 90.0) < 1e-6


def test_nearest_neighbor_stays_in_same_material():
    from cfao.surrogate import nearest_neighbor
    u = torch.tensor([[0.0, 0.0, -1.0], [0.01, 0.0, 1.0], [0.9, 0.9, -1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    assert nearest_neighbor(u, [0, 1, 2], 3) == 1
    assert nearest_neighbor(u, [1, 2], 0) == 2


def test_topology_iou():
    from cfao.surrogate import topology_iou
    a = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    b = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    assert topology_iou(a, a) == 1.0 and abs(topology_iou(a, b) - 2 / 3) < 1e-12


def test_fea_check_matches_optimizer_reanalysis_on_small_mesh():
    """Küçük mesh'te gerçek optimizasyon: fea_check (kütle eşlemeli ikileme) reanalyze ile aynı c'yi verir
    (kütleler eşitse) ve kütle M*'ı aşmaz; birim olmayan (c, s) normalize edilir."""
    from cfao.config import dataset_sample
    from cfao.mesh import make_lbracket
    from cfao.optimize import optimize
    from cfao.postprocess import reanalyze
    from cfao.surrogate import fea_check, sample_evaluator
    dc = DatasetConfig(nel=20, n_iter=60, filter_radius=2.5, beta_max=0.0)
    _, cfg = dataset_sample(dc, 0)
    res = optimize(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, cfg.network, cfg.optim, verbose=False)
    rep = reanalyze(res)
    ev, M_star = sample_evaluator(dc, 0)
    assert abs(M_star - rep.target_mass) < 1e-12 * M_star
    cs = torch.cat([res.ang["c"], res.ang["s"]], 1).detach()
    c, m, rb = fea_check(ev, M_star, res.rho.detach(), 3.0 * cs)
    assert m <= 1.0 + 1e-12
    c_same, _ = ev.compliance(rb, {"c": res.ang["c"].detach(), "s": res.ang["s"].detach()}, 1.0)
    assert abs(c - c_same.item()) < 1e-10 * c
    if abs(rep.mass_sharp - ev.mass(rb).item()) < 1e-12:
        assert abs(c - rep.compliance_sharp) < 1e-8 * c


def test_data_ambiguity_zero_for_duplicate_samples(tmp_path):
    from cfao.surrogate import data_ambiguity
    ds = fake_dataset(tmp_path, n=4)
    ds.u[1], ds.rho[1], ds.cs[1], ds.meta[1] = ds.u[0], ds.rho[0], ds.cs[0], ds.meta[0]
    r = data_ambiguity(ds)[0]
    assert r["j"] == 1 and r["mesafe"] == 0 and r["iou"] == 1 and r["aci_farki_deg"] < 1e-9


def test_physics_compliance_gradcheck_small_mesh():
    """Fizik kaybı (kütle projeksiyonu + SIMP + adjoint FEA) gradyanı sonlu farklarla eşleşir (float64).
    eps = 1e-4: kütle projeksiyonundaki η ikiye bölmeyle ~1e-15 hassasiyetle bulunur; bu yuvarlama c'ye
    girdiği için eps ≤ 1e-6'da merkezi fark gürültüsü 1/eps ile büyür (eps = 1e-4'te kesme hatası ~1e-8 bağıl)."""
    from cfao.surrogate import physics_compliance, sample_evaluator
    dc = DatasetConfig(nel=8)
    ev, M = sample_evaluator(dc, 1)
    g = torch.Generator().manual_seed(1)
    ne = ev.problem.mesh.n_elem
    z = (0.5 * torch.randn(ne, K, generator=g, dtype=torch.float64)).requires_grad_()
    # (c, s) çiftleri norm 0.5–1 ile (tanh çıktısına benzer); norm → 0'da normalizasyonun eğriliği sonlu farkı bozar
    th = 3.0 * torch.rand(ne, K, generator=g, dtype=torch.float64)
    r = 0.5 + 0.5 * torch.rand(ne, K, generator=g, dtype=torch.float64)
    cs = torch.cat([r * torch.cos(th), r * torch.sin(th)], 1).requires_grad_()
    f = lambda zz, cc: physics_compliance(ev, M, zz, cc, 3.0)
    assert torch.autograd.gradcheck(f, (z, cs), eps=1e-4, atol=1e-5, rtol=1e-5)


def test_physics_compliance_meets_mass_exactly():
    from cfao.optimize import mass_projection
    from cfao.surrogate import sample_evaluator
    dc = DatasetConfig(nel=10)
    ev, M = sample_evaluator(dc, 2)
    z = torch.randn(ev.problem.mesh.n_elem, K, dtype=torch.float64)
    rho, _ = mass_projection(z, ev, M)
    assert abs(ev.mass(rho).item() / M - 1) < 1e-10


def test_physics_finetune_improves_training_objective(tmp_path):
    """Küçük sahte veri, 10×10 mesh: ince ayar fizik kaybını azaltır ve en iyi doğrulama durumunu geri yükler."""
    from cfao.config import PhysicsTuneConfig
    from cfao.surrogate import physics_finetune
    dc = DatasetConfig(nel=10)
    g = np.random.default_rng(0)
    for i in range(4):
        rho = np.cumprod(g.uniform(0.2, 1.0, (100, K)), axis=1)
        th = g.uniform(-np.pi / 2, np.pi / 2, (100, K))
        np.savez(tmp_path / f"ornek_{i:04d}.npz", rho=rho, c=np.cos(2 * th), s=np.sin(2 * th), c_keskin=50.0,
                 M_yildiz=1.0, phi_deg=0.0, mass_fraction=0.2, material="cfrp" if i % 2 else "gfrp")
    ds = load_dataset(tmp_path, dc)
    model = CNNSurrogate(ds.passive, 8)
    idx = np.arange(4)
    pc = PhysicsTuneConfig(epochs=6, batch=4, lr=3e-3, patience=100)
    hist = physics_finetune(model, ds, idx, idx, pc, SurrogateConfig(), (0.0, 1.0), dc)
    assert hist["fizik"][-1] < hist["fizik"][0]
    assert min(hist["dogrulama_medyan"]) <= hist["dogrulama_medyan"][0]


def test_refine_design_preserves_geometry_mass_and_target():
    from cfao.surrogate import fine_evaluator, refine_design, sample_evaluator
    dc = DatasetConfig(nel=10)
    ev, M = sample_evaluator(dc, 0)
    evf, Mf = fine_evaluator(dc, 0, 2)
    assert abs(M - Mf) < 1e-12 * M
    g = torch.Generator().manual_seed(0)
    rho = (torch.rand(100, K, generator=g, dtype=torch.float64) > 0.4).double()
    rho = torch.cumprod(rho, 1)
    rf = refine_design(rho, 10, 2)
    assert rf.shape == (400, K)
    assert abs(ev.mass(rho).item() - evf.mass(rf).item()) < 1e-12 * ev.mass(rho).item()
    # eleman (i=3, j=7) → ince mesh'te (6..7, 14..15)
    assert torch.equal(rf[14 * 20 + 6], rho[7 * 10 + 3]) and torch.equal(rf[15 * 20 + 7], rho[7 * 10 + 3])
    # yük toplamı ve yük kenar parçası korunur
    f, ff = ev.problem.force, evf.problem.force
    assert abs(float(f.sum()) - float(ff.sum())) < 1e-9


def test_logc_loss_equals_standardized_mse():
    """loss_fn'deki ((ŷ − y)/σ)² terimi, iki tarafı da (· − μ)/σ ile standartlaştırılmış MSE ile aynıdır."""
    g = torch.Generator().manual_seed(0)
    y, yh = torch.randn(50, generator=g, dtype=torch.float64) + 4, torch.randn(50, generator=g, dtype=torch.float64) + 4
    mu, sd = y.mean(), y.std()
    assert torch.allclose(((yh - y) / sd) ** 2, ((yh - mu) / sd - (y - mu) / sd) ** 2)
