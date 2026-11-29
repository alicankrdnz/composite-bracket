"""Yük yönüne koşullu tek ağ: bir tasarım ailesini öğrenir, eğitimde görmediği açılarda tasarım üretir.

min_W (1/|Φ|) Σ_{φ ∈ Φ_eğitim} c_φ(W)/c_φ0,   her φ için M = M* (projeksiyon),  K(ρ_φ) u_φ = f_φ.
Test: φ ∉ Φ_eğitim için ağın tasarımı keskinleştirilir ve NN'siz FEA ile analiz edilir.
"""
from __future__ import annotations

import time
from dataclasses import replace

import torch

from .config import ConditionalConfig, ProjectConfig
from .laminate import apply_passive
from .mesh import make_lbracket
from .network import CFAONet, normalized_coords
from .optimize import DesignEvaluator, History, mass_projection, schedule, target_mass
from .postprocess import sharpen


def evaluator_for(cfg: ProjectConfig, phi_deg: float) -> DesignEvaluator:
    prob = make_lbracket(replace(cfg.geometry, load_angle_deg=phi_deg))
    return DesignEvaluator(prob, cfg.material, cfg.laminate, cfg.optim.angle_mode)


def design(net: CFAONet, x, ev: DesignEvaluator, phi_hat: float, M_star: float, T: float = 1.0):
    rho, ang = net(x, T, phi=phi_hat)
    rho, _ = mass_projection(net.last_rho_logits, ev, M_star)
    return apply_passive(rho, ev.problem.passive), ang


def optimize_conditional(cfg: ProjectConfig, cc: ConditionalConfig, verbose: bool = True):
    evs = {phi: evaluator_for(cfg, phi) for phi in cc.phi_train_deg}
    ev0 = next(iter(evs.values()))
    M_star = target_mass(ev0, cfg.optim)
    mesh = ev0.problem.mesh
    x = normalized_coords(mesh.elem_centers, mesh.width, mesh.height)
    net = CFAONet(cfg.laminate.n_max, cfg.network, M_star / ev0.full_mass(), cfg.optim.angle_mode,
                  len(cfg.laminate.discrete_angles_deg), conditional=True, cond_sigma=cc.cond_sigma)
    with torch.no_grad():
        net.angle_head.weight.mul_(cfg.optim.angle_init_scale)
    adam = torch.optim.Adam(net.parameters(), lr=cfg.optim.lr)
    hist, c0 = History(), {}
    hist.extra = {f"c_phi{phi:g}": [] for phi in evs}
    t0 = time.perf_counter()
    for it in range(cc.n_iter):
        p, T = schedule(cfg.optim, it)
        loss = 0.0
        for phi, ev in evs.items():
            rho, ang = design(net, x, ev, phi / cc.phi_scale_deg, M_star, T)
            u = ev.model.solve(ev.stiffness(rho, ang, p)[0])
            c = ev.model.force @ u
            c0.setdefault(phi, c.item())
            loss = loss + c / c0[phi] / len(evs)
            hist.extra[f"c_phi{phi:g}"].append(c.item())
        adam.zero_grad()
        loss.backward()
        adam.step()
        hist.compliance.append(loss.item())
        hist.p.append(p)
        if verbose and (it % 50 == 0 or it == cc.n_iter - 1):
            print(f"it {it:4d}  p {p:.2f}  ortalama c/c0 {loss.item():.4f}", flush=True)
    return net, M_star, hist, time.perf_counter() - t0


def evaluate(net: CFAONet, cfg: ProjectConfig, cc: ConditionalConfig, phi_deg: float, M_star: float):
    """Ağın φ için ürettiği tasarım → keskin ρ, açılar ve NN'siz FEA compliance'ı."""
    ev = evaluator_for(cfg, phi_deg)
    mesh = ev.problem.mesh
    x = normalized_coords(mesh.elem_centers, mesh.width, mesh.height)
    rho, ang = design(net, x, ev, phi_deg / cc.phi_scale_deg, M_star)
    with torch.no_grad():
        rho_b, ang_b = sharpen(rho.detach(), {k: v.detach() for k, v in ang.items()})
        c, u = ev.compliance(rho_b, ang_b, 1.0)
    return rho_b, {k: v.detach() for k, v in ang_b.items()}, c.item(), u.numpy(), ev


def cross_compliance(rho_b, ang_b, cfg: ProjectConfig, phi_deg: float) -> float:
    """Keskin bir tasarımın başka bir yük açısındaki compliance'ı (NN'siz)."""
    ev = evaluator_for(cfg, phi_deg)
    with torch.no_grad():
        return ev.compliance(rho_b, ang_b, 1.0)[0].item()
