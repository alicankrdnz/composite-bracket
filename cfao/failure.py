"""Katman gerilmeleri ve Tsai-Wu kırılma ölçüsü (SPEC §5).

σ̃ = ρ^q Q ε_12 (qp-relaxation),  FI = Fᵢσᵢ + Fᵢⱼσᵢσⱼ.
Güç oranı: S = 1/R = (b + √(b² + 4a)) / 2  (S ≤ 1 ⇔ FI ≤ 1).
Toplama: G = α (Σ S^P)^{1/P},  α ← max S / G (Le et al. 2010).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .config import LaminaMaterial
from .materials import reduced_stiffness

EPS_SQRT = 1e-30


def tsai_wu_coefficients(mat: LaminaMaterial) -> dict:
    F11 = 1.0 / (mat.Xt * mat.Xc)
    F22 = 1.0 / (mat.Yt * mat.Yc)
    return {"F1": 1.0 / mat.Xt - 1.0 / mat.Xc, "F2": 1.0 / mat.Yt - 1.0 / mat.Yc,
            "F11": F11, "F22": F22, "F66": 1.0 / mat.S ** 2, "F12": -0.5 * math.sqrt(F11 * F22)}


def strain_to_material(eps: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """eps (ne, 3) global, c/s (ne, K) veya skaler → (ne, K, 3) malzeme eksenlerinde [ε1, ε2, γ12]."""
    ex, ey, gxy = (eps[:, i : i + 1] for i in range(3))
    mean, half = 0.5 * (ex + ey), 0.5 * (ex - ey)
    e1 = mean + half * c + 0.5 * gxy * s
    e2 = mean - half * c - 0.5 * gxy * s
    g12 = -2 * half * s + gxy * c
    return torch.stack(torch.broadcast_tensors(e1, e2, g12), dim=-1)


# Gerilmenin okunduğu nokta kümeleri: None = eleman merkezi, 0..3 = 2×2 Gauss noktaları (element.GAUSS_POINTS).
POINTS = {"center": (None,), "gauss": (0, 1, 2, 3)}


def element_strain(ev, u: torch.Tensor, point: int | None = None) -> torch.Tensor:
    """ε = B u_e, (ne, 3). point None: merkez (ξ = η = 0); 0..3: Gauss noktası. u grafikteyse gradyan akar."""
    ue = u[torch.as_tensor(ev.problem.mesh.edof)]
    B = ev.basis.B_center if point is None else ev.basis.B_gauss[point]
    return ue @ B.T


def layer_stress(ev, u: torch.Tensor, rho: torch.Tensor, ang: dict, q: float, point: int | None = None,
                 p_w: float = 1.0) -> torch.Tensor:
    """qp-gevşetilmiş katman gerilmeleri σ̃ (ne, K, 3), malzeme eksenlerinde [σ1, σ2, τ12], verilen noktada.
    Ayrık modda aday açı gerilmeleri rijitlikle aynı ağırlıkla (w^p_w) karıştırılır."""
    Q = reduced_stiffness(ev.material)
    eps = element_strain(ev, u, point)
    if ev.mode == "continuous":
        sig = strain_to_material(eps, ang["c"], ang["s"]) @ Q.T
    elif ev.mode == "discrete":
        th = ev.cand_rad
        sig_i = strain_to_material(eps, torch.cos(2 * th)[None], torch.sin(2 * th)[None]) @ Q.T
        sig = torch.einsum("eki,eia->eka", ang["w"] ** p_w, sig_i)
    elif ev.mode == "fixed0":
        sig = (strain_to_material(eps, torch.ones(1, dtype=eps.dtype), torch.zeros(1, dtype=eps.dtype)) @ Q.T
               ).expand(rho.shape[0], rho.shape[1], 3)
    else:
        raise ValueError("Quasi-izotropik (yayılmış) modda katman gerilmesi tanımsız.")
    return rho.clamp_min(0.0)[..., None] ** q * sig


def layer_strength_ratio(ev, u: torch.Tensor, rho: torch.Tensor, ang: dict, q: float, F: dict,
                         dmo_interp: str = "index", point: int | None = None, p_w: float = 1.0) -> torch.Tensor:
    """qp-gevşetilmiş güç oranı S̃ (ne, K), verilen noktada (None = merkez)."""
    if ev.mode == "discrete" and dmo_interp == "index":
        eps = element_strain(ev, u, point)
        th = ev.cand_rad
        sig_i = strain_to_material(eps, torch.cos(2 * th)[None], torch.sin(2 * th)[None]) @ reduced_stiffness(ev.material).T
        S_i = strength_ratio_index(sig_i, F)
        return rho.clamp_min(0.0) ** q * torch.einsum("eki,ei->ek", ang["w"] ** p_w, S_i)
    if ev.mode == "discrete" and dmo_interp != "stress":
        raise ValueError(dmo_interp)
    return strength_ratio_index(layer_stress(ev, u, rho, ang, q, point, p_w), F)


def strength_ratio_points(ev, u: torch.Tensor, rho: torch.Tensor, ang: dict, q: float, F: dict,
                          dmo_interp: str = "index", points: str = "gauss", p_w: float = 1.0) -> torch.Tensor:
    """S̃ (ne, K, G): POINTS[points] kümesindeki her noktada güç oranı (G = 1 merkez, 4 Gauss)."""
    return torch.stack([layer_strength_ratio(ev, u, rho, ang, q, F, dmo_interp, g, p_w) for g in POINTS[points]],
                       dim=-1)


def tsai_wu_index(sig: torch.Tensor, F: dict) -> torch.Tensor:
    s1, s2, t12 = sig[..., 0], sig[..., 1], sig[..., 2]
    return (F["F1"] * s1 + F["F2"] * s2 + F["F11"] * s1 ** 2 + F["F22"] * s2 ** 2
            + F["F66"] * t12 ** 2 + 2 * F["F12"] * s1 * s2)


def strength_ratio_index(sig: torch.Tensor, F: dict) -> torch.Tensor:
    """S = 1/R = (b + √(b² + 4a)) / 2."""
    s1, s2, t12 = sig[..., 0], sig[..., 1], sig[..., 2]
    a = F["F11"] * s1 ** 2 + F["F22"] * s2 ** 2 + F["F66"] * t12 ** 2 + 2 * F["F12"] * s1 * s2
    b = F["F1"] * s1 + F["F2"] * s2
    return 0.5 * (b + torch.sqrt(b * b + 4 * a + EPS_SQRT))


def p_norm(S: torch.Tensor, P: float) -> torch.Tensor:
    """(Σ S^P)^{1/P}, taşmaya karşı max ile ölçekli (max gradyansız; değer aynı)."""
    m = S.detach().max().clamp_min(1e-300)
    return m * ((S / m) ** P).sum() ** (1.0 / P)


class TsaiWuConstraint:
    """optimize(..., extra_loss=...) için Tsai-Wu P-norm kısıtı, eşitsizlik AL ile."""

    def __init__(self, material: LaminaMaterial, q: float, P: float, al_mu: float,
                 al_every: int, alpha_damping: float = 0.5, safety_factor: float = 1.0,
                 exclude_load_radius: float = 0.0, start_iter: int = 0, ramp_iters: int = 0,
                 dmo_interp: str = "index", lr_factor: float = 1.0, points: str = "center"):
        self.F = tsai_wu_coefficients(material)
        self.q, self.P, self.mu, self.every, self.damp = q, P, al_mu, al_every, alpha_damping
        self.sf, self.r_ex = safety_factor, exclude_load_radius
        self.start, self.ramp = start_iter, ramp_iters
        self.lam, self.alpha, self.mask, self.last_Gn = 0.0, None, None, math.inf
        self.dmo_interp, self.lr_factor, self.points = dmo_interp, lr_factor, points

    @classmethod
    def from_config(cls, material, stress_cfg, al_every):
        sc = stress_cfg
        return cls(material, sc.q, sc.P, sc.al_mu, al_every, sc.alpha_damping, sc.safety_factor,
                   sc.exclude_load_radius, sc.start_iter, sc.ramp_iters, sc.dmo_interp, sc.lr_factor, sc.points)

    def __call__(self, ev, rho, ang, u, p, p_w, it, hist):
        if self.mask is None:
            self.mask = torch.as_tensor(constraint_mask(ev.problem, self.r_ex))
        S = self.sf * strength_ratio_points(ev, u, rho, ang, self.q, self.F, self.dmo_interp, self.points,
                                            p_w)[self.mask]
        G = p_norm(S, self.P)
        s_max, g_val = S.max().item(), G.item()
        if self.alpha is None:
            self.alpha = s_max / g_val
        Gn = self.alpha * G
        h = torch.log(Gn)
        active = it >= self.start
        mu = self.mu * min(1.0, (it - self.start + 1) / max(self.ramp, 1)) if active else 0.0
        if active:
            term = (torch.clamp(self.lam + mu * h, min=0.0) ** 2 - self.lam ** 2) / (2 * mu)
        else:
            term = 0.0 * h

        self.last_Gn = Gn.item()
        for k, v in (("G_TW", Gn.item()), ("S_max", s_max), ("alpha", self.alpha), ("lam_TW", self.lam)):
            hist.extra.setdefault(k, []).append(v)
        self.alpha = self.damp * (s_max / g_val) + (1 - self.damp) * self.alpha
        if active and (it + 1) % self.every == 0:
            self.lam = max(0.0, self.lam + mu * h.item())
        return term


    def allows_stop(self, it: int, tol: float = 1e-3) -> bool:
        """Optimizör yakınsama ile durabilir mi? Kısıt tam devrede (rampa bitti) ve sağlanmış olmalı.
        Gün 7'de bu kontrol yokken ayrık koşu, kısıt SF·S = 2.2 ile ihlal edilmişken it 296'da durdu.
        """
        return it >= self.start + self.ramp and self.last_Gn <= 1.0 + tol


def constraint_mask(problem, radius: float) -> np.ndarray:
    """(ne,) bool: aktif ve yük düğümlerinden radius'tan uzak elemanlar (kısıta girenler)."""
    mesh = problem.mesh
    keep = ~np.asarray(problem.passive)
    if radius > 0 and len(problem.load_nodes):
        ln = mesh.node_coords[problem.load_nodes]
        d = np.min(np.linalg.norm(mesh.elem_centers[:, None, :] - ln[None], axis=2), axis=1)
        keep &= d > radius
    return keep


def failure_report(ev, rho_b: torch.Tensor, ang_b: dict, u, corner_xy=None, corner_radius=10.0,
                   exclude_load_radius: float = 0.0, points: str = "gauss") -> tuple[dict, np.ndarray]:
    """Keskin tasarım için (SF'siz, gerçek yükte): max S, max FI (klasik Tsai-Wu), yük bölgesi
    hariç max S, iç köşe max S ve eleman başına max_k S alanı. Varsayılan: 2×2 Gauss noktalarının en büyüğü
    (merkez nokta ince çubuklarda eğilme gerilmesini görmez). "S_max_merkez": karşılaştırma için merkez değeri.
    """
    with torch.no_grad():
        u = torch.as_tensor(u)
        F = tsai_wu_coefficients(ev.material)
        solid = rho_b > 0.5
        S = (strength_ratio_points(ev, u, rho_b, ang_b, 1.0, F, points=points).max(-1).values) * solid
        FI_g = torch.stack([tsai_wu_index(layer_stress(ev, u, rho_b, ang_b, 1.0, g), F) for g in POINTS[points]],
                           -1).max(-1).values
        FI = torch.where(solid, FI_g, torch.full_like(S, -np.inf))
        S_el = S.max(1).values.numpy()
        S_center = (layer_strength_ratio(ev, u, rho_b, ang_b, 1.0, F) * solid).max(1).values.numpy()
        mask = constraint_mask(ev.problem, exclude_load_radius)
        out = {"S_max_tum": float(S_el.max()), "S_max": float(S_el[mask].max()), "nokta": points,
               "S_max_merkez": float(S_center[mask].max()),
               "FI_max": float(FI.max(1).values.numpy()[mask].max()),
               "kritik_xy": ev.problem.mesh.elem_centers[np.argmax(np.where(mask, S_el, -1))].tolist()}
        if corner_xy is not None:
            d = np.linalg.norm(ev.problem.mesh.elem_centers - np.asarray(corner_xy), axis=1)
            out["S_max_kose"] = float(S_el[d < corner_radius].max())
        return out, S_el
