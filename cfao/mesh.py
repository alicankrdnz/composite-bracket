"""Yapısal Q4 grid ve L-braket tanımı (SPEC §1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import DTYPE, GeometryConfig


@dataclass
class StructuredMesh:
    nelx: int
    nely: int
    dx: float
    dy: float

    def __post_init__(self):
        nx, ny = self.nelx + 1, self.nely + 1
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
        self.node_coords = np.stack([i.ravel() * self.dx, j.ravel() * self.dy], axis=1)

        ei, ej = np.meshgrid(np.arange(self.nelx), np.arange(self.nely), indexing="xy")
        ei, ej = ei.ravel(), ej.ravel()
        n0 = ej * nx + ei
        self.elem_nodes = np.stack([n0, n0 + 1, n0 + 1 + nx, n0 + nx], axis=1)
        self.edof = np.empty((self.n_elem, 8), dtype=np.int64)
        self.edof[:, 0::2] = 2 * self.elem_nodes
        self.edof[:, 1::2] = 2 * self.elem_nodes + 1
        self.elem_centers = self.node_coords[self.elem_nodes].mean(axis=1)

    @property
    def n_elem(self) -> int:
        return self.nelx * self.nely

    @property
    def n_node(self) -> int:
        return (self.nelx + 1) * (self.nely + 1)

    @property
    def n_dof(self) -> int:
        return 2 * self.n_node

    @property
    def width(self) -> float:
        return self.nelx * self.dx

    @property
    def height(self) -> float:
        return self.nely * self.dy

    def elem_coords(self) -> torch.Tensor:
        """(ne, 4, 2) eleman düğüm koordinatları (genel q4_stiffness için)."""
        return torch.as_tensor(self.node_coords[self.elem_nodes], dtype=DTYPE)

    def nodes_where(self, mask_fn) -> np.ndarray:
        """mask_fn(x, y) → bool dizisi; koşulu sağlayan düğüm numaraları."""
        x, y = self.node_coords[:, 0], self.node_coords[:, 1]
        return np.nonzero(mask_fn(x, y))[0]


def dofs_of(nodes: np.ndarray, which: str = "xy") -> np.ndarray:
    """Düğüm listesinden DOF listesi. which ∈ {'x', 'y', 'xy'}."""
    out = []
    if "x" in which:
        out.append(2 * nodes)
    if "y" in which:
        out.append(2 * nodes + 1)
    return np.sort(np.concatenate(out))


@dataclass
class Problem:
    """Bir tasarım problemi: mesh + pasif maske + BC + yük vektörü."""
    mesh: StructuredMesh
    passive: np.ndarray
    fixed_dofs: np.ndarray
    force: np.ndarray
    load_nodes: np.ndarray


def make_lbracket(geo: GeometryConfig) -> Problem:
    mesh = StructuredMesh(geo.nelx, geo.nely, geo.dx, geo.dy)
    tol = 1e-9 * max(geo.width, geo.height)
    x_arm = geo.width - geo.cutout_w
    y_arm = geo.height - geo.cutout_h

    xc, yc = mesh.elem_centers[:, 0], mesh.elem_centers[:, 1]
    passive = (xc > x_arm) & (yc > y_arm)

    top = mesh.nodes_where(lambda x, y: (np.abs(y - geo.height) < tol) & (x <= x_arm + tol))
    fixed = dofs_of(top, "xy")

    right = mesh.nodes_where(lambda x, y: (np.abs(x - geo.width) < tol) & (y <= y_arm + tol))
    right = right[np.argsort(-mesh.node_coords[right, 1])][: geo.n_load_nodes]
    force = np.zeros(mesh.n_dof)
    phi = np.radians(geo.load_angle_deg)
    force[2 * right] = geo.load_total * np.sin(phi) / len(right)
    force[2 * right + 1] = -geo.load_total * np.cos(phi) / len(right)
    return Problem(mesh, passive, fixed, force, right)


LBracket = Problem


def make_cantilever(nelx: int, nely: int, L: float, H: float, load: float,
                    n_load_nodes: int = 3) -> Problem:
    """Konsol (Gün 3 test problemi): sol kenar ankastre, sağ kenar ortasında aşağı yük."""
    mesh = StructuredMesh(nelx, nely, L / nelx, H / nely)
    tol = 1e-9 * max(L, H)
    fixed = dofs_of(mesh.nodes_where(lambda x, y: x < tol), "xy")
    right = mesh.nodes_where(lambda x, y: np.abs(x - L) < tol)
    right = right[np.argsort(np.abs(mesh.node_coords[right, 1] - 0.5 * H))][:n_load_nodes]
    force = np.zeros(mesh.n_dof)
    force[2 * right + 1] = -load / len(right)
    return Problem(mesh, np.zeros(mesh.n_elem, dtype=bool), fixed, force, right)


def make_mbb(nelx: int, nely: int, L: float, H: float, load: float,
             n_load_nodes: int = 2) -> Problem:
    """Yarım MBB kirişi: sol kenar simetri (u_x = 0), sağ alt köşe makara (u_y = 0),
    sol üst köşede aşağı yük (simetri düzleminde, toplam yükün yarısı).
    """
    mesh = StructuredMesh(nelx, nely, L / nelx, H / nely)
    tol = 1e-9 * max(L, H)
    left = mesh.nodes_where(lambda x, y: x < tol)
    corner = mesh.nodes_where(lambda x, y: (np.abs(x - L) < tol) & (y < tol))
    fixed = np.union1d(dofs_of(left, "x"), dofs_of(corner, "y"))
    top = mesh.nodes_where(lambda x, y: np.abs(y - H) < tol)
    top = top[np.argsort(mesh.node_coords[top, 0])][:n_load_nodes]
    force = np.zeros(mesh.n_dof)
    force[2 * top + 1] = -load / len(top)
    return Problem(mesh, np.zeros(mesh.n_elem, dtype=bool), fixed, force, top)
