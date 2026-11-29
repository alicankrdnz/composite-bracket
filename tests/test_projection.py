"""Kütle projeksiyonu: M = M* tam sağlanır ve kapalı fonksiyon gradyanı doğrudur."""
import torch

from cfao.config import CFRP_T300_5208, LaminateConfig, NetworkConfig, OptimConfig
from cfao.mesh import make_cantilever
from cfao.optimize import DesignEvaluator, mass_projection, optimize

D = torch.float64


def setup():
    prob = make_cantilever(4, 2, 4.0, 2.0, 1.0, n_load_nodes=1)
    ev = DesignEvaluator(prob, CFRP_T300_5208, LaminateConfig(n_max=3, t_ply=1.0), "fixed0")
    M_star = 0.4 * ev.full_mass()
    return ev, M_star


def test_projection_hits_target_mass():
    ev, M_star = setup()
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        z = 3 * torch.randn(8, 3, generator=g, dtype=D)
        rho, _ = mass_projection(z, ev, M_star)
        assert abs(ev.mass(rho).item() / M_star - 1) < 1e-12
        assert torch.all(rho[:, 1:] <= rho[:, :-1] + 1e-15)


def test_projection_gradient_gradcheck():
    """z → (projeksiyon) → ρ → c. Gradyan, M = M* manifoldu üzerinde tam türevdir."""
    ev, M_star = setup()
    z = torch.randn(8, 3, generator=torch.Generator().manual_seed(1), dtype=D, requires_grad=True)
    scale = CFRP_T300_5208.E1

    def c_of(z):
        rho, _ = mass_projection(z, ev, M_star)
        return scale * ev.compliance(rho, {}, 3.0)[0]

    assert torch.autograd.gradcheck(c_of, (z,), eps=1e-6, atol=1e-5, rtol=1e-4)
    rho, _ = mass_projection(z, ev, M_star)
    (gm,) = torch.autograd.grad(ev.mass(rho), z)
    assert gm.abs().max() < 1e-12 * M_star


def test_optimize_with_projection_exact_mass():
    prob = make_cantilever(32, 16, 80.0, 40.0, 100.0)
    opt = OptimConfig(n_iter=80, mass_fraction=0.25, mass_mode="projection", p_every=10)
    res = optimize(prob, CFRP_T300_5208, LaminateConfig(n_max=2), NetworkConfig(), opt, verbose=False)
    assert max(abs(m - 1) for m in res.history.mass_ratio) < 1e-10
    assert res.history.compliance[-1] < 0.5 * res.history.compliance[0]
