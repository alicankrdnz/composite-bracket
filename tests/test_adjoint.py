"""Gün 2: adjoint LinearSolve, compliance ve SIMP duyarlılıkları."""
import math

import numpy as np
import pytest
import torch

from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY
from cfao.element import RectQ4Basis
from cfao.fea import Assembler, FEModel, LinearSolve, solve
from cfao.laminate import apply_passive, mass, membrane_stiffness
from cfao.materials import qbar, reduced_stiffness
from cfao.mesh import StructuredMesh, dofs_of

D = torch.float64


def small_cantilever(nelx=4, nely=3):
    """Sol kenar ankastre, sağ üst köşeye eğik yük. O(1) birimler."""
    mesh = StructuredMesh(nelx, nely, 1.0, 1.0)
    x, y = mesh.node_coords[:, 0], mesh.node_coords[:, 1]
    fixed = dofs_of(np.nonzero(x < 1e-9)[0])
    f = np.zeros(mesh.n_dof)
    tip = np.nonzero((np.abs(x - nelx) < 1e-9) & (np.abs(y - nely) < 1e-9))[0][0]
    f[2 * tip], f[2 * tip + 1] = 0.3, -1.0
    return mesh, FEModel(mesh.edof, mesh.n_dof, fixed, f)


def random_Ke(mesh, seed=0):
    """Elemandan elemana farklı açılı, boyutsuz Q̄/Q11 rijitlikleri."""
    g = torch.Generator().manual_seed(seed)
    theta = math.pi * torch.rand(mesh.n_elem, generator=g, dtype=D)
    A = qbar(CFRP_T300_5208, theta) / reduced_stiffness(CFRP_T300_5208)[0, 0]
    return RectQ4Basis(mesh.dx, mesh.dy).stiffness(A)


def test_solve_matches_day1_solver():
    mesh, model = small_cantilever()
    Ke = random_Ke(mesh)
    u_ref = solve(Assembler(mesh.edof, mesh.n_dof).assemble(Ke), model.force.numpy(), model.fixed)
    assert np.allclose(model.solve(Ke).numpy(), u_ref, rtol=1e-13, atol=1e-14)


def test_gradcheck_general_loss_wrt_Ke_and_f():
    """Genel kayıp L = wᵀu + ‖u‖² (λ ≠ u durumu), girdiler K_e ve f."""
    mesh, model = small_cantilever(3, 2)
    Ke = random_Ke(mesh).detach().requires_grad_(True)
    f = model.force.clone().requires_grad_(True)
    w = torch.randn(mesh.n_dof, generator=torch.Generator().manual_seed(1), dtype=D)

    def loss(Ke, f):
        u = LinearSolve.apply(Ke, f, model)
        return w @ u + (u * u).sum()

    assert torch.autograd.gradcheck(loss, (Ke, f), eps=1e-6, atol=1e-7, rtol=1e-6)


def test_gradcheck_vector_output():
    """u'nun tamamının Jacobian'ı (tüm grad_u yönleri)."""
    mesh, model = small_cantilever(2, 2)
    Ke = random_Ke(mesh).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda K: model.solve(K), (Ke,), eps=1e-6, atol=1e-7)


def test_gradcheck_catches_wrong_adjoint():
    """İşaret hatalı bir backward gradcheck'ten geçmemeli (test hassasiyeti kanıtı)."""
    class Wrong(LinearSolve):
        @staticmethod
        def backward(ctx, grad_u):
            gK, gf, _ = LinearSolve.backward(ctx, grad_u)
            return -gK, gf, None

    mesh, model = small_cantilever(2, 2)
    Ke = random_Ke(mesh).detach().requires_grad_(True)
    ok = torch.autograd.gradcheck(lambda K: model.force @ Wrong.apply(K, model.force, model),
                                  (Ke,), eps=1e-6, atol=1e-7, raise_exception=False)
    assert not ok


def test_compliance_adjoint_is_minus_ue_ueT():
    """Compliance için λ = u ⇒ ∂c/∂K_e = −u_e u_eᵀ."""
    mesh, model = small_cantilever(5, 3)
    Ke = random_Ke(mesh).detach().requires_grad_(True)
    u = model.solve(Ke)
    c = model.force @ u
    c.backward()
    ue = u.detach().numpy()[mesh.edof]
    expected = -ue[:, :, None] * ue[:, None, :]
    assert np.allclose(Ke.grad.numpy(), expected, rtol=1e-12, atol=1e-15)


def test_compliance_gradient_wrt_force_is_2u():
    """c = fᵀ K⁻¹ f ⇒ dc/df = 2u (açık terim u + adjoint terimi λ = u)."""
    mesh, model = small_cantilever()
    f = model.force.clone().requires_grad_(True)
    u = model.solve(random_Ke(mesh), f)
    (f @ u).backward()
    u_np = u.detach().numpy()
    assert np.allclose(f.grad.numpy()[model.free], 2 * u_np[model.free], rtol=1e-12)
    assert np.all(f.grad.numpy()[model.fixed] == 0.0)


def laminate_setup(mesh, n_layers=2, seed=3):
    g = torch.Generator().manual_seed(seed)
    rho = 0.2 + 0.7 * torch.rand(mesh.n_elem, n_layers, generator=g, dtype=D)
    theta = math.pi * torch.rand(mesh.n_elem, n_layers, generator=g, dtype=D)
    Qb = qbar(GFRP_EGLASS_EPOXY, theta) / reduced_stiffness(GFRP_EGLASS_EPOXY)[0, 0]
    return rho, Qb


@pytest.mark.parametrize("p", [1.0, 3.0])
def test_dc_drho_matches_analytic_simp(p):
    """Autograd ∂c/∂ρ_ek ≡ −(1−ρ_min) p ρ^(p−1) u_eᵀ K_e[t Q̄_ek] u_e  (SPEC Gün 2 kabul testi)."""
    mesh, model = small_cantilever(8, 4)
    basis = RectQ4Basis(mesh.dx, mesh.dy)
    t, rho_min = 0.125, 1e-9
    rho, Qb = laminate_setup(mesh)
    rho.requires_grad_(True)

    Ke = basis.stiffness(membrane_stiffness(rho, Qb, t, p, rho_min))
    u = model.solve(Ke)
    c = model.force @ u
    c.backward()

    ue = u.detach()[torch.as_tensor(mesh.edof)]
    K0 = basis.stiffness(t * Qb)
    uKu = torch.einsum("ea,ekab,eb->ek", ue, K0, ue)
    analytic = -(1 - rho_min) * p * rho.detach() ** (p - 1) * uKu
    assert torch.allclose(rho.grad, analytic, rtol=1e-10, atol=0)
    assert torch.all(rho.grad < 0)


def test_gradcheck_full_pipeline_rho_to_compliance():
    """ρ → A (SIMP, p=3) → K_e → u → c zinciri, gradcheck."""
    mesh, model = small_cantilever(3, 2)
    basis = RectQ4Basis(mesh.dx, mesh.dy)
    rho, Qb = laminate_setup(mesh)
    rho.requires_grad_(True)

    def c_of(rho):
        Ke = basis.stiffness(membrane_stiffness(rho, Qb, 1.0, 3.0, 1e-9))
        return model.compliance(Ke)

    assert torch.autograd.gradcheck(c_of, (rho,), eps=1e-6, atol=1e-7, rtol=1e-6)


def test_mass_value_and_gradient():
    mesh = StructuredMesh(4, 3, 2.0, 1.5)
    rho = torch.rand(mesh.n_elem, 3, dtype=D, requires_grad=True)
    t, dens = 0.125, CFRP_T300_5208.density_kg_per_mm3
    area = mesh.dx * mesh.dy
    M = mass(rho, area, t, dens)
    assert math.isclose(M.item(), dens * t * area * rho.sum().item(), rel_tol=1e-14)
    full = mass(torch.ones(1, 4, dtype=D), 1e4, 0.125, dens)
    assert math.isclose(full.item(), 7.95e-3, rel_tol=1e-12)
    assert torch.autograd.gradcheck(lambda r: mass(r, area, 1.0, 1.0), (rho,))


def test_passive_mask_zeroes_density_and_gradient():
    rho = torch.rand(6, 2, dtype=D, requires_grad=True)
    passive = np.array([False, True, False, True, False, False])
    r = apply_passive(rho, passive)
    assert torch.all(r[passive] == 0)
    r.sum().backward()
    assert torch.all(rho.grad[passive] == 0) and torch.all(rho.grad[~passive] == 1)
