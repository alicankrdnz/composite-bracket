"""Doğrulama problemleri: konsol kiriş ve tek eksenli çekme şeridi."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import LaminaMaterial
from .element import RectQ4Basis
from .fea import Assembler, solve
from .materials import qbar
from .mesh import StructuredMesh, dofs_of


@dataclass
class BeamResult:
    nely: int
    nelx: int
    delta_fe: float
    delta_eb: float
    delta_timo: float

    @property
    def err_timo(self) -> float:
        return self.delta_fe / self.delta_timo - 1.0

    @property
    def err_eb(self) -> float:
        return self.delta_fe / self.delta_eb - 1.0


def effective_moduli(mat: LaminaMaterial, theta: float) -> tuple[float, float]:
    S = torch.linalg.inv(qbar(mat, theta))
    return 1.0 / S[0, 0].item(), 1.0 / S[2, 2].item()


def parabolic_edge_loads(y_nodes: np.ndarray, H: float, P: float, t: float) -> np.ndarray:
    """Kenar düğümlerine parabolik kayma yükünün tutarlı düğüm kuvvetleri (toplam = P)."""
    yc = 0.5 * H
    tau = lambda y: 1.5 * P / (t * H) * (1.0 - ((y - yc) / (0.5 * H)) ** 2)
    f = np.zeros(len(y_nodes))
    for k in range(len(y_nodes) - 1):
        y0, y1 = y_nodes[k], y_nodes[k + 1]
        ym, h = 0.5 * (y0 + y1), y1 - y0
        f[k] += h / 6 * (tau(y0) + 4 * 0.5 * tau(ym)) * t
        f[k + 1] += h / 6 * (4 * 0.5 * tau(ym) + tau(y1)) * t
    return f


def cantilever(mat: LaminaMaterial, theta: float, nely: int, L: float = 100.0,
               H: float = 5.0, t: float = 1.0, P: float = 1.0) -> BeamResult:
    nelx = int(round(nely * L / H))
    mesh = StructuredMesh(nelx, nely, L / nelx, H / nely)
    A = t * qbar(mat, theta)
    Ke = RectQ4Basis(mesh.dx, mesh.dy).stiffness(A).expand(mesh.n_elem, 8, 8)
    K = Assembler(mesh.edof, mesh.n_dof).assemble(Ke)

    tol = 1e-9 * L
    x, y = mesh.node_coords[:, 0], mesh.node_coords[:, 1]
    root = np.nonzero(x < tol)[0]
    tip = np.nonzero(np.abs(x - L) < tol)[0]
    tip = tip[np.argsort(y[tip])]
    f = np.zeros(mesh.n_dof)
    f[2 * tip + 1] = -parabolic_edge_loads(y[tip], H, P, t)

    u = solve(K, f, dofs_of(root, "xy"))
    mid = tip[np.argmin(np.abs(y[tip] - 0.5 * H))]
    delta_fe = -u[2 * mid + 1]

    Ex, Gxy = effective_moduli(mat, theta)
    I = t * H ** 3 / 12.0
    d_eb = P * L ** 3 / (3 * Ex * I)
    d_t = d_eb + P * L / (5.0 / 6.0 * Gxy * t * H)
    return BeamResult(nely, nelx, delta_fe, d_eb, d_t)


def tension_strip(mat: LaminaMaterial, theta: float, nelx: int = 10, nely: int = 4,
                  L: float = 20.0, H: float = 5.0, t: float = 1.0, F: float = 100.0):
    """Tek eksenli çekme. Sol kenar u=0 (makara), sol alt düğüm v=0."""
    mesh = StructuredMesh(nelx, nely, L / nelx, H / nely)
    A = t * qbar(mat, theta)
    Ke = RectQ4Basis(mesh.dx, mesh.dy).stiffness(A).expand(mesh.n_elem, 8, 8)
    K = Assembler(mesh.edof, mesh.n_dof).assemble(Ke)
    tol = 1e-9 * L
    x, y = mesh.node_coords[:, 0], mesh.node_coords[:, 1]
    left = np.nonzero(x < tol)[0]
    right = np.nonzero(np.abs(x - L) < tol)[0]
    corner = np.nonzero((x < tol) & (y < tol))[0]
    fixed = np.union1d(2 * left, 2 * corner + 1)
    f = np.zeros(mesh.n_dof)
    w = np.full(len(right), 1.0)
    w[np.argmin(y[right])] = w[np.argmax(y[right])] = 0.5
    f[2 * right] = F * w / w.sum()
    u = solve(K, f, fixed)
    S = torch.linalg.inv(qbar(mat, theta)).numpy()
    sigma = F / (t * H)
    exact = np.empty(mesh.n_dof)
    exact[0::2] = S[0, 0] * sigma * x
    exact[1::2] = S[0, 1] * sigma * y + S[0, 2] * sigma * x
    return u, exact
