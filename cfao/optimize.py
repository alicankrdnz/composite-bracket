"""NN ağırlıkları üzerinde kütle kısıtlı compliance minimizasyonu (SPEC §7).

min_W c = fᵀu,  M(W) = M*.  AL: L = c/c0 + λg + (μ/2)g², λ ← λ + μg.
Continuation: p = min(p_end, p_start + p_step ⌊it/p_every⌋);  ayrık mod T geometrik azalır.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import DTYPE, LaminaMaterial, LaminateConfig, MATERIALS, NetworkConfig, OptimConfig
from .direct import DirectField
from .element import RectQ4Basis
from .fea import FEModel
from .laminate import apply_passive, mass, membrane_stiffness
from .materials import invariants, qbar, qbar_from_cs
from .mesh import Problem
from .network import CFAONet, angle_from_cs, normalized_coords


def quasi_isotropic_q(U) -> torch.Tensor:
    """Quasi-izotropik laminatın birim kalınlık başına membran rijitliği (Tsai-Pagano)."""
    U1, _, _, U4, U5 = U
    return torch.tensor([[U1, U4, 0.0], [U4, U1, 0.0], [0.0, 0.0, U5]], dtype=DTYPE)


class DesignEvaluator:
    """Bir problem + malzeme + açı modu için (ρ, açı parametreleri, p) → compliance, kütle."""

    def __init__(self, problem: Problem, material: LaminaMaterial, lam: LaminateConfig,
                 angle_mode: str = "continuous"):
        self.problem, self.material, self.lam, self.mode = problem, material, lam, angle_mode
        mesh = problem.mesh
        self.model = FEModel(mesh.edof, mesh.n_dof, problem.fixed_dofs, problem.force)
        self.basis = RectQ4Basis(mesh.dx, mesh.dy)
        self.U = invariants(material)
        self.elem_area = mesh.dx * mesh.dy
        self.n_active = int((~problem.passive).sum())
        self.cand_rad = torch.tensor([math.radians(a) for a in lam.discrete_angles_deg], dtype=DTYPE)
        self.Q_cand = qbar(material, self.cand_rad)
        self.Q_fixed = {"fixed0": qbar(material, 0.0), "qi": quasi_isotropic_q(self.U)}.get(angle_mode)

    def full_mass(self, density_kg_per_mm3: float | None = None) -> float:
        """Tüm aktif alan, N_max katman dolu kütle."""
        d = self.material.density_kg_per_mm3 if density_kg_per_mm3 is None else density_kg_per_mm3
        return d * self.lam.t_ply * self.lam.n_max * self.elem_area * self.n_active

    def layer_qbar(self, rho: torch.Tensor, ang: dict, p_w: float = 1.0) -> torch.Tensor:
        """(ne, K, 3, 3) katman rijitlikleri."""
        if self.mode == "continuous":
            return qbar_from_cs(self.U, ang["c"], ang["s"])
        if self.mode == "discrete":
            return torch.einsum("eki,iab->ekab", ang["w"] ** p_w, self.Q_cand)
        return self.Q_fixed.expand(*rho.shape, 3, 3)

    def layer_theta(self, rho: torch.Tensor, ang: dict) -> torch.Tensor | None:
        """Grafik/hizalanma için katman açısı (radyan). qi modunda tanımsız → None."""
        if self.mode == "continuous":
            return angle_from_cs(ang["c"], ang["s"])
        if self.mode == "discrete":
            return self.cand_rad[ang["w"].argmax(-1)]
        if self.mode == "fixed0":
            return torch.zeros_like(rho)
        return None

    def stiffness(self, rho, ang, p, p_w=1.0):
        rho = apply_passive(rho, self.problem.passive)
        A = membrane_stiffness(rho, self.layer_qbar(rho, ang, p_w), self.lam.t_ply, p, self.lam.rho_min)
        return self.basis.stiffness(A), rho

    def compliance(self, rho, ang, p, p_w=1.0):
        Ke, _ = self.stiffness(rho, ang, p, p_w)
        u = self.model.solve(Ke)
        return self.model.force @ u, u

    def mass(self, rho):
        rho = apply_passive(rho, self.problem.passive)
        return mass(rho, self.elem_area, self.lam.t_ply, self.material.density_kg_per_mm3)


@dataclass
class History:
    compliance: list = field(default_factory=list)
    mass_ratio: list = field(default_factory=list)
    p: list = field(default_factory=list)
    p_w: list = field(default_factory=list)
    temperature: list = field(default_factory=list)
    gray: list = field(default_factory=list)
    angle_gray: list = field(default_factory=list)
    multiplier: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


@dataclass
class OptimResult:
    net: CFAONet | DirectField
    rho: torch.Tensor
    ang: dict
    history: History
    target_mass: float
    evaluator: DesignEvaluator
    iterations: int
    seconds: float


def target_mass(ev: DesignEvaluator, opt: OptimConfig) -> float:
    """M* = mass_fraction · (referans malzeme yoğunluğuyla tam dolu aktif alan kütlesi).
    Referans malzeme sabit olduğundan iki malzemede M* aynıdır; V* = M*/ρ_malz değişir.
    """
    ref = MATERIALS[opt.ref_material_key]
    return opt.mass_fraction * ev.full_mass(ref.density_kg_per_mm3)


def gray_level(rho: torch.Tensor, passive: np.ndarray) -> float:
    """Aktif elemanlarda ortalama 4ρ(1−ρ): 0 → tamamen ikili, 1 → her yer 0.5."""
    r = rho[torch.as_tensor(~passive)]
    return (4 * r * (1 - r)).mean().item()


def angle_gray_level(rho: torch.Tensor, ang: dict) -> float:
    """Ayrık modda 1 − max_i w (dolu katmanlarda ortalama): 0 → her katmanda tek açı."""
    if "w" not in ang:
        return 0.0
    solid = rho > 0.5
    if not solid.any():
        return 0.0
    return (1 - ang["w"].max(-1).values)[solid].mean().item()


def mass_projection(z: torch.Tensor, ev: DesignEvaluator, M_star: float):
    """ρ = cumprod(σ(z + η)) ile M(ρ) = M* olacak skaler η'yı bulur (kütle kısıtı tam sağlanır)."""
    zd = z.detach()
    m_of = lambda eta, zz: ev.mass(torch.cumprod(torch.sigmoid(zz + eta), dim=-1))
    lo, hi = -60.0, 60.0
    with torch.no_grad():
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if m_of(mid, zd).item() < M_star:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-15:
                break
    eta = 0.5 * (lo + hi)
    et = torch.tensor(eta, dtype=DTYPE, requires_grad=True)
    (dm,) = torch.autograd.grad(m_of(et, zd), et)
    eta_eff = eta - (m_of(eta, z) - M_star) / dm.item()
    return torch.cumprod(torch.sigmoid(z + eta_eff), dim=-1), eta


def schedule(opt: OptimConfig, it: int) -> tuple[float, float]:
    p = min(opt.p_end, opt.p_start + opt.p_step * (it // opt.p_every))
    frac = min(it / max(opt.t_iters, 1), 1.0)
    T = opt.t_start * (opt.t_end / opt.t_start) ** frac
    return p, T


def beta_at(opt: OptimConfig, it: int) -> float:
    """Heaviside keskinliği β: beta_start'tan itibaren her beta_every iterasyonda 2 katı (1 → beta_max); 0 = kapalı."""
    if opt.beta_max <= 0 or it < opt.beta_start:
        return 0.0
    return min(opt.beta_max, 2.0 ** ((it - opt.beta_start) // opt.beta_every))


def continuation_done(opt: OptimConfig, it: int) -> bool:
    """Tüm continuation çizelgeleri son değerinde mi? Yakınsama kontrolü ancak bundan sonra durdurabilir.
    p → p_end, ayrık modda sıcaklık → t_end ve (varsa) Heaviside β → beta_max."""
    p, _ = schedule(opt, it)
    ok = p >= opt.p_end and (opt.angle_mode != "discrete" or it >= opt.t_iters)
    if opt.beta_max > 0:
        ok = ok and beta_at(opt, it) >= opt.beta_max
    return ok


def optimize(problem: Problem, material: LaminaMaterial, lam: LaminateConfig,
             net_cfg: NetworkConfig, opt: OptimConfig, verbose: bool = True,
             extra_loss=None, init_net: CFAONet | None = None,
             fixed_ang: dict | None = None) -> OptimResult:
    """extra_loss(ev, rho, ang, u, p, p_w, it, hist) → ek kayıp terimi (Gün 5 Tsai-Wu kancası)."""
    ev = DesignEvaluator(problem, material, lam, opt.angle_mode)
    M_star = target_mass(ev, opt)
    init_fraction = M_star / ev.full_mass()
    if not 0 < init_fraction < 1:
        raise ValueError(f"Hedef kütle bu malzemeyle sağlanamaz (V*/V = {init_fraction:.3f}).")

    mesh = problem.mesh
    x = normalized_coords(mesh.elem_centers, mesh.width, mesh.height)
    if opt.parametrization == "direct":
        if opt.mass_mode != "al":
            raise ValueError("direct parametrizasyon yalnızca mass_mode='al' ile (filtre projeksiyonla uyumsuz)")
        net = DirectField(problem, lam.n_max, init_fraction, opt.angle_mode, len(lam.discrete_angles_deg),
                          opt.filter_radius, net_cfg.seed)
    else:
        net = CFAONet(lam.n_max, net_cfg, init_fraction, opt.angle_mode, len(lam.discrete_angles_deg))
    if init_net is not None:
        net.load_state_dict(init_net.state_dict())
    elif net.angle_head is not None and opt.angle_init_scale != 1.0:
        with torch.no_grad():
            net.angle_head.weight.mul_(opt.angle_init_scale)
    adam = torch.optim.Adam(net.parameters(), lr=opt.lr)
    hist = History()
    lam_mult, c0, calm = 0.0, None, 0
    t0 = time.perf_counter()

    for it in range(opt.n_iter):
        if extra_loss is not None and it > 0 and it == getattr(extra_loss, "start", -1):
            adam = torch.optim.Adam(net.parameters(), lr=opt.lr * getattr(extra_loss, "lr_factor", 1.0))
        p, T = schedule(opt, it)
        if opt.beta_max > 0 and it >= opt.beta_start:
            net.beta = beta_at(opt, it)
        rho, ang = net(x, T)
        if fixed_ang is not None:
            ang = fixed_ang
        if opt.mass_mode == "projection":
            rho, _ = mass_projection(net.last_rho_logits, ev, M_star)
        rho = apply_passive(rho, problem.passive)
        p_w = p if opt.dmo_pw is None else opt.dmo_pw
        Ke, _ = ev.stiffness(rho, ang, p, p_w=p_w)
        u = ev.model.solve(Ke)
        comp = ev.model.force @ u
        g = ev.mass(rho) / M_star - 1.0
        if c0 is None:
            c0 = comp.item()
        loss = comp / c0
        if opt.mass_mode == "al":
            loss = loss + lam_mult * g + 0.5 * opt.al_mu * g * g
        if extra_loss is not None:
            loss = loss + extra_loss(ev, rho, ang, u, p, p_w, it, hist)

        adam.zero_grad()
        loss.backward()
        adam.step()
        if opt.mass_mode == "al" and (it + 1) % opt.al_every == 0:
            lam_mult += opt.al_mu * g.item()

        hist.compliance.append(comp.item())
        hist.mass_ratio.append(1.0 + g.item())
        hist.p.append(p)
        hist.p_w.append(p_w)
        hist.temperature.append(T)
        hist.gray.append(gray_level(rho.detach(), problem.passive))
        hist.angle_gray.append(angle_gray_level(rho.detach(), {k: v.detach() for k, v in ang.items()}))
        hist.multiplier.append(lam_mult)

        if verbose and (it % 25 == 0 or it == opt.n_iter - 1):
            print(f"it {it:4d}  p {p:.2f}  T {T:.3f}  c {comp.item():.5e}  M/M* {1 + g.item():.4f}  "
                  f"gri {hist.gray[-1]:.3f}  açı-gri {hist.angle_gray[-1]:.3f}")

        if it > 0:
            dc = abs(hist.compliance[-1] - hist.compliance[-2]) / hist.compliance[-1]
            done_cont = continuation_done(opt, it)
            ok = done_cont and dc < opt.tol_rel_change and abs(g.item()) < opt.tol_mass
            if extra_loss is not None and hasattr(extra_loss, "allows_stop"):
                ok = ok and extra_loss.allows_stop(it)
            calm = calm + 1 if ok else 0
            if calm >= opt.tol_patience:
                if verbose:
                    print(f"yakınsadı: it {it}")
                break

    with torch.no_grad():
        rho, ang = net(x, schedule(opt, it)[1])
    if fixed_ang is not None:
        ang = fixed_ang
    if opt.mass_mode == "projection":
        rho, _ = mass_projection(net.last_rho_logits.detach(), ev, M_star)
    rho = apply_passive(rho.detach(), problem.passive)
    return OptimResult(net, rho, ang, hist, M_star, ev, it + 1, time.perf_counter() - t0)
