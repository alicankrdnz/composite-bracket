"""Gün 2: tam boyutlu L-braket (gerçek birimler) üzerinde adjoint gradyanı kontrolü."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import ProjectConfig
from cfao.element import RectQ4Basis
from cfao.fea import FEModel
from cfao.laminate import apply_passive, membrane_stiffness
from cfao.materials import qbar
from cfao.mesh import make_lbracket

H_TAYLOR = (1e-1, 5e-2, 2.5e-2, 1.25e-2, 6.25e-3)


def build(cfg: ProjectConfig, seed: int = 0, p: float = 3.0):
    geo, lam = cfg.geometry, cfg.laminate
    lb = make_lbracket(geo)
    mesh = lb.mesh
    model = FEModel(mesh.edof, mesh.n_dof, lb.fixed_dofs, lb.force)
    basis = RectQ4Basis(mesh.dx, mesh.dy)
    g = torch.Generator().manual_seed(seed)
    theta = math.pi * torch.rand(mesh.n_elem, lam.n_max, generator=g, dtype=torch.float64)
    Qb = qbar(cfg.material, theta)

    def c_of(rho):
        A = membrane_stiffness(apply_passive(rho, lb.passive), Qb, lam.t_ply, p, lam.rho_min)
        return model.compliance(basis.stiffness(A))

    rho = 0.3 + 0.6 * torch.rand(mesh.n_elem, lam.n_max, generator=g, dtype=torch.float64)
    d = torch.randn(rho.shape, generator=g, dtype=torch.float64)
    d[torch.as_tensor(lb.passive)] = 0.0
    d = d / d.norm()
    return c_of, rho, d, lb, model


def taylor_test(c_of, rho, d, grad):
    """r0, r1 dizileri ve gözlenen eğimler."""
    with torch.no_grad():
        c0 = c_of(rho).item()
        r0, r1 = [], []
        for h in H_TAYLOR:
            ch = c_of(rho + h * d).item()
            r0.append(abs(ch - c0))
            r1.append(abs(ch - c0 - h * (grad * d).sum().item()))
    r0, r1 = np.array(r0), np.array(r1)
    return r0, r1, np.log2(r0[:-1] / r0[1:]), np.log2(r1[:-1] / r1[1:])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for key in ("cfrp", "gfrp"):
        cfg = ProjectConfig(material_key=key)
        c_of, rho, d, lb, model = build(cfg)
        rho.requires_grad_(True)
        c_of(rho)
        t0 = time.perf_counter()
        c = c_of(rho)
        t1 = time.perf_counter()
        c.backward()
        t2 = time.perf_counter()
        grad = rho.grad.detach().clone()
        rho = rho.detach()

        print(f"\n=== {cfg.material.name} ===")
        print(f"mesh {cfg.geometry.nelx}×{cfg.geometry.nely}, aktif eleman {int((~lb.passive).sum())}, "
              f"serbest DOF {len(model.free)}, katman {cfg.laminate.n_max}")
        print(f"c = {c.item():.6e} N·mm   forward {1e3 * (t1 - t0):.0f} ms, backward {1e3 * (t2 - t1):.0f} ms")
        print(f"pasif elemanlarda max |∂c/∂ρ| = {grad[torch.as_tensor(lb.passive)].abs().max().item():.1e}")

        r0, r1, s0, s1 = taylor_test(c_of, rho, d, grad)
        print("Taylor testi:      h          r0 (O(h))     r1 (O(h²))")
        for h, a, b in zip(H_TAYLOR, r0, r1):
            print(f"              {h:9.2e}   {a:11.4e}   {b:11.4e}")
        print(f"  eğim r0: {np.round(s0, 3)}   (beklenen 1)")
        print(f"  eğim r1: {np.round(s1, 3)}   (beklenen 2)")

if __name__ == "__main__":
    main()
