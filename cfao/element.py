"""Q4 bilineer izoparametrik eleman, anizotropik düzlem gerilme membranı.

K_e = ∫ Bᵀ A B dA ≈ Σ_gp Bᵀ A B det J (2×2 Gauss, tam integrasyon). A: membran rijitliği [N/mm].
Dikdörtgen elemanda K_e, A'nın 6 bileşenine lineerdir: K_e = Σ_c A_c K^(c).
"""
from __future__ import annotations

import math

import torch

from .config import DTYPE

_G = 1.0 / math.sqrt(3.0)
GAUSS_POINTS = torch.tensor([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]], dtype=DTYPE)
NODE_XI = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=DTYPE)

A_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def shape_derivatives_ref(xi: float, eta: float) -> torch.Tensor:
    """∂N_a/∂ξ, ∂N_a/∂η referans koordinatlarda, şekil (4, 2)."""
    xa, ea = NODE_XI[:, 0], NODE_XI[:, 1]
    dN_dxi = 0.25 * xa * (1 + ea * eta)
    dN_deta = 0.25 * ea * (1 + xa * xi)
    return torch.stack([dN_dxi, dN_deta], dim=-1)


def b_matrix(dNdx: torch.Tensor) -> torch.Tensor:
    """(…, 4, 2) fiziksel türevlerden B (…, 3, 8)."""
    shape = dNdx.shape[:-2]
    B = torch.zeros(*shape, 3, 8, dtype=dNdx.dtype)
    B[..., 0, 0::2] = dNdx[..., 0]
    B[..., 1, 1::2] = dNdx[..., 1]
    B[..., 2, 0::2] = dNdx[..., 1]
    B[..., 2, 1::2] = dNdx[..., 0]
    return B


def q4_b_at(xy: torch.Tensor, xi: float, eta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Verilen (ξ, η) noktasında B (ne, 3, 8) ve det J (ne,)."""
    dNref = shape_derivatives_ref(xi, eta)
    J = torch.einsum("ai,eaj->eij", dNref, xy)
    detJ = torch.linalg.det(J)
    if torch.any(detJ <= 0):
        raise ValueError("det J ≤ 0: eleman ters dönmüş veya düğüm sırası CCW değil.")
    dNdx = torch.einsum("ai,eji->eaj", dNref, torch.linalg.inv(J))
    return b_matrix(dNdx), detJ


def q4_stiffness(xy: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Genel (çarpık olabilen) Q4 elemanlar için K_e (ne, 8, 8)."""
    ne = xy.shape[0]
    A = A.expand(ne, 3, 3) if A.dim() == 2 else A
    Ke = torch.zeros(ne, 8, 8, dtype=DTYPE)
    for xi, eta in GAUSS_POINTS.tolist():
        B, detJ = q4_b_at(xy, xi, eta)
        Ke = Ke + torch.einsum("eki,ekl,elj,e->eij", B, A, B, detJ)
    return Ke


def rect_element_coords(dx: float, dy: float) -> torch.Tensor:
    """Orijinde dx × dy dikdörtgen eleman, (1, 4, 2)."""
    return torch.tensor([[[0.0, 0.0], [dx, 0.0], [dx, dy], [0.0, dy]]], dtype=DTYPE)


def a_components(A: torch.Tensor) -> torch.Tensor:
    """(…, 3, 3) simetrik A → (…, 6) bileşen vektörü (A_COMPONENTS sırası)."""
    return torch.stack([A[..., i, j] for i, j in A_COMPONENTS], dim=-1)


class RectQ4Basis:
    """Özdeş dx × dy dikdörtgen elemanlar için ön-hesaplanmış temel matrisler."""

    def __init__(self, dx: float, dy: float):
        self.dx, self.dy = dx, dy
        xy = rect_element_coords(dx, dy)
        basis = []
        for i, j in A_COMPONENTS:
            E = torch.zeros(3, 3, dtype=DTYPE)
            E[i, j] = 1.0
            E[j, i] = 1.0
            basis.append(q4_stiffness(xy, E)[0])
        self.K_basis = torch.stack(basis)
        self.B_center, _ = q4_b_at(xy, 0.0, 0.0)
        self.B_center = self.B_center[0]
        # 2×2 Gauss noktalarında B (4, 3, 8). Merkezde düzlem içi eğilme modunun şekil değişimi sıfırdır
        # (ε_x ∝ η terimi ξ = η = 0'da kaybolur); ince çubuklarda gerilme bu yüzden Gauss noktalarında okunur.
        self.B_gauss = torch.stack([q4_b_at(xy, xi, eta)[0][0] for xi, eta in GAUSS_POINTS.tolist()])

    def stiffness(self, A: torch.Tensor) -> torch.Tensor:
        """A (ne, 3, 3) veya (3, 3) → K_e (ne, 8, 8) ya da (8, 8). Autograd uyumlu."""
        return torch.einsum("...c,cij->...ij", a_components(A), self.K_basis)
