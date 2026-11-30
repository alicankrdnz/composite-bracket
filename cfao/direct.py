"""NN'siz klasik parametrizasyon (karşılaştırma referansı): eleman başına değişken + yoğunluk filtresi.

ρ_k = H cumprod(σ(z))_k,  H_ij ∝ max(0, r − |x_i − x_j|) yalnızca aktif j üzerinden (Bruns & Tortorelli).
Sürekli açı: (ã, b̃) = H (a, b),  (cos 2θ, sin 2θ) = (ã, b̃)/‖(ã, b̃)‖.
İsteğe bağlı Heaviside projeksiyonu (β > 0): ρ̄ = [tanh βη + tanh β(ρ̃ − η)] / [tanh βη + tanh β(1 − η)], η = 0.5.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree
from torch import nn

from .config import DTYPE
from .mesh import Problem
from .network import ANGLE_MODES, initial_layer_bias


def density_filter(problem: Problem, radius: float) -> torch.Tensor:
    """Satır toplamı 1 olan seyrek filtre matrisi (ne × ne). Pasif satırlar birim (kendine eşit)."""
    xc = problem.mesh.elem_centers
    active = ~np.asarray(problem.passive)
    pairs = cKDTree(xc).query_pairs(radius, output_type="ndarray")
    i = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(len(xc))])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(len(xc))])
    w = radius - np.linalg.norm(xc[i] - xc[j], axis=1)
    keep = (active[i] & active[j]) | (i == j)
    H = sp.coo_matrix((w[keep], (i[keep], j[keep])), shape=(len(xc), len(xc))).tocsr()
    H = sp.diags(1.0 / np.asarray(H.sum(1)).ravel()) @ H
    H = H.tocoo()
    return torch.sparse_coo_tensor(np.vstack([H.row, H.col]), H.data, H.shape, dtype=DTYPE,
                                   check_invariants=True).coalesce()


class DirectField(nn.Module):
    """CFAONet ile aynı arayüz: forward(x, T) → (ρ, açı sözlüğü); x kullanılmaz."""

    def __init__(self, problem: Problem, n_layers: int, init_fraction: float, mode: str = "continuous",
                 n_candidates: int = 4, radius: float = 2.5, seed: int = 0):
        super().__init__()
        if mode not in ANGLE_MODES:
            raise ValueError(mode)
        g = torch.Generator().manual_seed(seed)
        ne = problem.mesh.n_elem
        self.n_layers, self.mode, self.n_candidates = n_layers, mode, n_candidates
        self.H = density_filter(problem, radius)
        b = initial_layer_bias(n_layers, init_fraction)
        self.z = nn.Parameter(b + 0.1 * torch.randn(ne, n_layers, generator=g, dtype=DTYPE))
        shape = {"continuous": (ne, n_layers, 2), "discrete": (ne, n_layers, n_candidates)}.get(mode)
        self.angle = nn.Parameter(torch.randn(*shape, generator=g, dtype=DTYPE)) if shape else None
        self.angle_head = None
        self.last_rho_logits = None
        self.beta = 0.0

    def smooth(self, v: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(self.H, v.reshape(v.shape[0], -1)).reshape(v.shape)

    def forward(self, x: torch.Tensor | None = None, temperature: float = 1.0):
        rho = self.smooth(torch.cumprod(torch.sigmoid(self.z), dim=-1))
        if self.beta > 0:
            b, eta = self.beta, 0.5
            rho = (math.tanh(b * eta) + torch.tanh(b * (rho - eta))) / (math.tanh(b * eta) + math.tanh(b * (1 - eta)))
        if self.mode == "continuous":
            ab = self.smooth(self.angle)
            norm = torch.sqrt((ab * ab).sum(-1) + 1e-12)
            return rho, {"c": ab[..., 0] / norm, "s": ab[..., 1] / norm}
        if self.mode == "discrete":
            return rho, {"w": torch.softmax(self.smooth(self.angle) / temperature, dim=-1)}
        return rho, {}
