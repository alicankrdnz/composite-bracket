"""Patch testi (çarpık mesh, tam anizotropik malzeme)."""
import math

import numpy as np
import torch

from cfao.config import CFRP_T300_5208
from cfao.element import GAUSS_POINTS, q4_b_at, q4_stiffness
from cfao.fea import Assembler, solve
from cfao.materials import qbar
from cfao.mesh import StructuredMesh, dofs_of

A_COEF = (0.01, 2.0e-3, -1.0e-3)
B_COEF = (-0.02, 1.5e-3, 3.0e-3)


def distorted_mesh(seed=1):
    mesh = StructuredMesh(4, 4, 1.0, 1.0)
    rng = np.random.default_rng(seed)
    x, y = mesh.node_coords[:, 0], mesh.node_coords[:, 1]
    interior = (x > 0) & (x < 4) & (y > 0) & (y < 4)
    mesh.node_coords[interior] += rng.uniform(-0.3, 0.3, size=(interior.sum(), 2))
    return mesh, ~interior


def exact_field(xy):
    u = A_COEF[0] + A_COEF[1] * xy[:, 0] + A_COEF[2] * xy[:, 1]
    v = B_COEF[0] + B_COEF[1] * xy[:, 0] + B_COEF[2] * xy[:, 1]
    out = np.empty(2 * len(xy))
    out[0::2], out[1::2] = u, v
    return out


def test_displacement_patch_test_distorted_anisotropic():
    mesh, boundary = distorted_mesh()
    A = 0.5 * qbar(CFRP_T300_5208, math.radians(30.0))
    xy = mesh.elem_coords()
    K = Assembler(mesh.edof, mesh.n_dof).assemble(q4_stiffness(xy, A))

    u_exact = exact_field(mesh.node_coords)
    bdofs = dofs_of(np.nonzero(boundary)[0])
    u = solve(K, np.zeros(mesh.n_dof), bdofs, u_exact[bdofs])

    assert np.abs(u - u_exact).max() < 1e-12 * np.abs(u_exact).max()

    eps_exact = torch.tensor([A_COEF[1], B_COEF[2], A_COEF[2] + B_COEF[1]], dtype=torch.float64)
    ue = torch.as_tensor(u[mesh.edof])
    for xi, eta in GAUSS_POINTS.tolist() + [[0.0, 0.0]]:
        B, _ = q4_b_at(xy, xi, eta)
        eps = torch.einsum("eij,ej->ei", B, ue)
        assert torch.allclose(eps, eps_exact.expand_as(eps), rtol=0, atol=1e-12)
        sig = eps @ A.T
        assert torch.allclose(sig, (A @ eps_exact).expand_as(sig), rtol=0, atol=1e-9)

    interior_dofs = np.setdiff1d(np.arange(mesh.n_dof), bdofs)
    r = K @ u
    assert np.abs(r[interior_dofs]).max() < 1e-10 * np.abs(r).max()
