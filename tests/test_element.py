"""Q4 eleman: simetri, temel-matris yöntemi, rijit cisim modları."""
import math

import numpy as np
import pytest
import torch

from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY
from cfao.element import RectQ4Basis, q4_stiffness, rect_element_coords
from cfao.fea import Assembler
from cfao.materials import qbar
from cfao.mesh import StructuredMesh

T = 0.5

DISTORTED = torch.tensor([[[0.0, 0.0], [2.2, 0.3], [1.9, 1.7], [-0.2, 1.2]]], dtype=torch.float64)


def rigid_body_vectors(xy: np.ndarray) -> np.ndarray:
    """(n_node, 2) koordinatlar → 3 rijit cisim hareketi (ndof, 3): öteleme x, y, dönme."""
    n = xy.shape[0]
    R = np.zeros((2 * n, 3))
    R[0::2, 0] = 1.0
    R[1::2, 1] = 1.0
    R[0::2, 2] = -xy[:, 1]
    R[1::2, 2] = xy[:, 0]
    return R


def count_zero_eigs(K: np.ndarray, rtol=1e-10) -> int:
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    assert w.min() > -rtol * w.max(), "negatif özdeğer: K pozitif yarı-tanımlı değil"
    return int(np.sum(np.abs(w) < rtol * w.max()))


@pytest.mark.parametrize("theta_deg", [0.0, 30.0, -45.0, 90.0])
@pytest.mark.parametrize("geom", ["rect", "distorted"])
def test_single_element_rigid_body_modes(theta_deg, geom):
    A = T * qbar(CFRP_T300_5208, math.radians(theta_deg))
    xy = rect_element_coords(1.5, 1.0) if geom == "rect" else DISTORTED
    Ke = q4_stiffness(xy, A)[0].numpy()
    assert np.allclose(Ke, Ke.T, rtol=0, atol=1e-12 * np.abs(Ke).max())
    assert count_zero_eigs(Ke) == 3
    R = rigid_body_vectors(xy[0].numpy())
    assert np.abs(Ke @ R).max() < 1e-10 * np.abs(Ke).max()


def test_assembled_free_mesh_has_three_zero_eigenvalues():
    """BC'siz montajlı 4×3 mesh: tam olarak 3 sıfır özdeğer (hourglass yok)."""
    mesh = StructuredMesh(4, 3, 1.0, 1.3)
    basis = RectQ4Basis(mesh.dx, mesh.dy)
    theta = torch.linspace(-1.0, 1.0, mesh.n_elem, dtype=torch.float64)
    A = T * qbar(GFRP_EGLASS_EPOXY, theta)
    K = Assembler(mesh.edof, mesh.n_dof).assemble(basis.stiffness(A)).toarray()
    assert count_zero_eigs(K) == 3
    R = rigid_body_vectors(mesh.node_coords)
    assert np.abs(K @ R).max() < 1e-10 * np.abs(K).max()


def test_basis_method_equals_direct_integration():
    """K_e = Σ_c A_c K^(c) ≡ doğrudan Gauss integrasyonu (rastgele simetrik A)."""
    torch.manual_seed(0)
    M = torch.randn(10, 3, 3, dtype=torch.float64)
    A = M @ M.transpose(-1, -2) + 3 * torch.eye(3, dtype=torch.float64)
    basis = RectQ4Basis(0.7, 1.1)
    xy = rect_element_coords(0.7, 1.1).expand(10, 4, 2)
    assert torch.allclose(basis.stiffness(A), q4_stiffness(xy, A), rtol=1e-13, atol=1e-13)


def test_inverted_element_rejected():
    xy = rect_element_coords(1.0, 1.0)[:, [0, 3, 2, 1]]
    with pytest.raises(ValueError):
        q4_stiffness(xy, torch.eye(3, dtype=torch.float64))
