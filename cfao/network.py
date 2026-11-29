"""Sinir ağı ile yeniden parametrizasyon (TOuNN tarzı, SPEC §6).

γ(x) = [sin 2πxB, cos 2πxB], B ~ N(0, σ²);  ρ_k = ∏_{j≤k} sigmoid(z_j)  (ρ_1 ≥ … ≥ ρ_N);
sürekli açı: (cos 2θ, sin 2θ) = (a, b)/‖(a, b)‖.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .config import DTYPE, NetworkConfig


def normalized_coords(centers: np.ndarray, width: float, height: float) -> torch.Tensor:
    """Eleman merkezlerini [−1, 1]'e ölçekle (en-boy oranı korunur: büyük kenar → [−1, 1])."""
    half = 0.5 * max(width, height)
    c = np.asarray(centers, dtype=np.float64) - np.array([0.5 * width, 0.5 * height])
    return torch.as_tensor(c / half, dtype=DTYPE)


def initial_layer_bias(n_layers: int, target_fraction: float) -> float:
    """Başlangıçta tüm s_k = s0 olsun; ortalama ρ = (1/N) Σ_k s0^k = hedef doluluk."""
    lo, hi = 1e-6, 1 - 1e-9
    for _ in range(200):
        s0 = 0.5 * (lo + hi)
        mean = np.mean([s0 ** k for k in range(1, n_layers + 1)])
        lo, hi = (s0, hi) if mean < target_fraction else (lo, s0)
    return math.log(s0 / (1 - s0))


class FourierFeatures(nn.Module):
    def __init__(self, n_in: int, n_freq: int, sigma: float, generator: torch.Generator):
        super().__init__()
        self.register_buffer("B", sigma * torch.randn(n_in, n_freq, generator=generator, dtype=DTYPE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 2 * math.pi * x @ self.B
        return torch.cat([torch.sin(z), torch.cos(z)], dim=-1)


ANGLE_MODES = ("continuous", "discrete", "fixed0", "qi")


class CFAONet(nn.Module):
    """(x, y[, φ]) → ρ (ne, N) ve açı parametreleri: continuous {c, s}, discrete {w}, fixed0/qi {}.

    conditional=True: yük açısı φ̂ ∈ [−1, 1] ek girdi olur, özelliklere [φ̂, sin πφ̂, cos πφ̂] eklenir.
    cond_sigma verilirse φ̂ ayrıca Fourier fazına girer: γ = [sin 2π(xB + φ̂b), cos 2π(xB + φ̂b)],
    b ~ N(0, cond_sigma²); böylece açı değişince uzaysal desen de değişebilir.
    """

    def __init__(self, n_layers: int, cfg: NetworkConfig, init_fraction: float,
                 mode: str = "continuous", n_candidates: int = 4, conditional: bool = False,
                 cond_sigma: float | None = None):
        super().__init__()
        if mode not in ANGLE_MODES:
            raise ValueError(mode)
        g = torch.Generator().manual_seed(cfg.seed)
        self.n_layers, self.mode, self.n_candidates = n_layers, mode, n_candidates
        self.features = FourierFeatures(2, cfg.n_freq, cfg.fourier_sigma, g)
        if conditional and cond_sigma is not None:
            self.register_buffer("cond_B", cond_sigma * torch.randn(1, cfg.n_freq, generator=g, dtype=DTYPE))
        else:
            self.cond_B = None

        self.conditional = conditional
        layers, width = [], 2 * cfg.n_freq + (3 if conditional else 0)
        for _ in range(cfg.depth):
            layers += [nn.Linear(width, cfg.hidden, dtype=DTYPE), nn.SiLU()]
            width = cfg.hidden
        self.trunk = nn.Sequential(*layers)
        self.rho_head = nn.Linear(width, n_layers, dtype=DTYPE)
        n_ang = {"continuous": 2 * n_layers, "discrete": n_candidates * n_layers}.get(mode, 0)
        self.angle_head = nn.Linear(width, n_ang, dtype=DTYPE) if n_ang else None

        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    bound = 1 / math.sqrt(m.in_features)
                    m.weight.copy_(bound * (2 * torch.rand(m.weight.shape, generator=g, dtype=DTYPE) - 1))
                    m.bias.zero_()
            self.rho_head.weight.mul_(0.1)
            self.rho_head.bias.fill_(initial_layer_bias(n_layers, init_fraction))

    def forward(self, x: torch.Tensor, temperature: float = 1.0, phi: float | None = None):
        """temperature: yalnızca ayrık mod. phi: koşullu ağda normalize yük açısı φ̂."""
        if self.cond_B is not None:
            z = 2 * math.pi * (x @ self.features.B + phi * self.cond_B)
            f = torch.cat([torch.sin(z), torch.cos(z)], dim=-1)
        else:
            f = self.features(x)
        if self.conditional:
            c = torch.tensor([phi, math.sin(math.pi * phi), math.cos(math.pi * phi)], dtype=DTYPE)
            f = torch.cat([f, c.expand(f.shape[0], 3)], dim=-1)
        h = self.trunk(f)
        self.last_rho_logits = self.rho_head(h)
        rho = torch.cumprod(torch.sigmoid(self.last_rho_logits), dim=-1)
        if self.mode == "continuous":
            ab = self.angle_head(h).view(-1, self.n_layers, 2)
            norm = torch.sqrt((ab * ab).sum(-1) + 1e-12)
            return rho, {"c": ab[..., 0] / norm, "s": ab[..., 1] / norm}
        if self.mode == "discrete":
            z = self.angle_head(h).view(-1, self.n_layers, self.n_candidates)
            return rho, {"w": torch.softmax(z / temperature, dim=-1)}
        return rho, {}


def angle_from_cs(c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """θ = ½ atan2(sin2θ, cos2θ) ∈ (−π/2, π/2]."""
    return 0.5 * torch.atan2(s, c)
