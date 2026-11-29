"""Değişken katmanlı laminatın membran rijitliği (SIMP) ve kütlesi (SPEC §4.1, §7).

A_e = t_ply Σ_k [ρ_min + (1 − ρ_min) ρ_ek^p] Q̄_ek,   M = ρ_malz Σ_e Σ_k ρ_ek · alan_e · t_ply.
"""
from __future__ import annotations

import numpy as np
import torch


def simp_weight(rho: torch.Tensor, p: float, rho_min: float) -> torch.Tensor:
    return rho_min + (1.0 - rho_min) * rho ** p


def membrane_stiffness(rho: torch.Tensor, Qbar: torch.Tensor, t_ply: float,
                       p: float, rho_min: float) -> torch.Tensor:
    """rho (ne, K), Qbar (ne, K, 3, 3) → A (ne, 3, 3) [N/mm]."""
    return t_ply * torch.einsum("ek,ekij->eij", simp_weight(rho, p, rho_min), Qbar)


def apply_passive(rho: torch.Tensor, passive: np.ndarray) -> torch.Tensor:
    """Pasif elemanlarda ρ = 0 (NN çıktısından bağımsız). rho (ne, K)."""
    active = torch.as_tensor(~np.asarray(passive), dtype=rho.dtype)
    return rho * active[:, None]


def mass(rho: torch.Tensor, elem_area: float | torch.Tensor, t_ply: float,
         density_kg_per_mm3: float) -> torch.Tensor:
    """Toplam kütle [kg]. rho (ne, K)."""
    return density_kg_per_mm3 * t_ply * torch.sum(rho.sum(dim=1) * elem_area)
