"""Lamina rijitliği, Tsai-Pagano invaryantları ve dönmüş rijitlik Q̄(θ).

Q̄ = T⁻¹ Q T⁻ᵀ; invaryant yolu: Q̄, (cos 2θ, sin 2θ, cos 4θ, sin 4θ)'nın lineer fonksiyonu.
"""
from __future__ import annotations

import math

import torch

from .config import DTYPE, LaminaMaterial


def reduced_stiffness(mat: LaminaMaterial) -> torch.Tensor:
    """Malzeme eksenlerinde indirgenmiş rijitlik Q (3×3, MPa)."""
    nu21 = mat.nu12 * mat.E2 / mat.E1
    delta = 1.0 - mat.nu12 * nu21
    Q11 = mat.E1 / delta
    Q22 = mat.E2 / delta
    Q12 = mat.nu12 * mat.E2 / delta
    Q66 = mat.G12
    return torch.tensor([[Q11, Q12, 0.0],
                         [Q12, Q22, 0.0],
                         [0.0, 0.0, Q66]], dtype=DTYPE)


def invariants(mat: LaminaMaterial) -> tuple[float, float, float, float, float]:
    """Tsai-Pagano invaryantları U1..U5 (MPa)."""
    Q = reduced_stiffness(mat)
    Q11, Q22, Q12, Q66 = Q[0, 0].item(), Q[1, 1].item(), Q[0, 1].item(), Q[2, 2].item()
    U1 = (3 * Q11 + 3 * Q22 + 2 * Q12 + 4 * Q66) / 8
    U2 = (Q11 - Q22) / 2
    U3 = (Q11 + Q22 - 2 * Q12 - 4 * Q66) / 8
    U4 = (Q11 + Q22 + 6 * Q12 - 4 * Q66) / 8
    U5 = (Q11 + Q22 - 2 * Q12 + 4 * Q66) / 8
    return U1, U2, U3, U4, U5


def qbar_from_cs(U: tuple, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Q̄ (…, 3, 3), girdi c = cos2θ, s = sin2θ (aynı şekilli tensörler)."""
    U1, U2, U3, U4, U5 = U
    c4 = 2 * c * c - 1
    s4 = 2 * s * c
    Q11 = U1 + U2 * c + U3 * c4
    Q22 = U1 - U2 * c + U3 * c4
    Q12 = U4 - U3 * c4
    Q66 = U5 - U3 * c4
    Q16 = 0.5 * U2 * s + U3 * s4
    Q26 = 0.5 * U2 * s - U3 * s4
    row0 = torch.stack([Q11, Q12, Q16], dim=-1)
    row1 = torch.stack([Q12, Q22, Q26], dim=-1)
    row2 = torch.stack([Q16, Q26, Q66], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def qbar(mat: LaminaMaterial, theta: torch.Tensor | float) -> torch.Tensor:
    """Q̄(θ), θ radyan. İnvaryant yolu."""
    theta = torch.as_tensor(theta, dtype=DTYPE)
    return qbar_from_cs(invariants(mat), torch.cos(2 * theta), torch.sin(2 * theta))


def stress_transform(theta: torch.Tensor | float) -> torch.Tensor:
    """Gerilme dönüşüm matrisi T(θ): [σ1, σ2, τ12] = T [σx, σy, τxy]."""
    theta = torch.as_tensor(theta, dtype=DTYPE)
    m, n = torch.cos(theta), torch.sin(theta)
    row0 = torch.stack([m * m, n * n, 2 * m * n], dim=-1)
    row1 = torch.stack([n * n, m * m, -2 * m * n], dim=-1)
    row2 = torch.stack([-m * n, m * n, m * m - n * n], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def qbar_classical(mat: LaminaMaterial, theta: torch.Tensor | float) -> torch.Tensor:
    """Q̄ = T⁻¹ Q T⁻ᵀ (doğrulama referansı; optimizasyonda kullanılmaz)."""
    T = stress_transform(theta)
    Tinv = torch.linalg.inv(T)
    return Tinv @ reduced_stiffness(mat) @ Tinv.transpose(-1, -2)


def deg(angle_deg: float) -> float:
    """Derece → radyan (okunabilirlik için)."""
    return math.radians(angle_deg)
