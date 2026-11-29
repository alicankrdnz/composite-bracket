"""Mesh numaralandırması ve L-braket tanımı."""
import numpy as np
import torch

from cfao.config import CFRP_T300_5208, GeometryConfig, LaminateConfig
from cfao.element import RectQ4Basis
from cfao.fea import Assembler, reactions, solve
from cfao.materials import qbar
from cfao.mesh import StructuredMesh, make_lbracket


def test_numbering_and_ccw_orientation():
    m = StructuredMesh(3, 2, 1.0, 2.0)
    assert m.n_elem == 6 and m.n_node == 12 and m.n_dof == 24
    xy = m.node_coords[m.elem_nodes]
    x, y = xy[..., 0], xy[..., 1]
    area = 0.5 * np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, axis=1)
    assert np.allclose(area, 2.0)
    assert np.all(m.edof[:, 0::2] % 2 == 0) and np.all(m.edof[:, 1::2] == m.edof[:, 0::2] + 1)


def test_lbracket_definition():
    geo = GeometryConfig()
    lb = make_lbracket(geo)
    assert lb.passive.sum() == 60 * 60
    assert len(lb.fixed_dofs) == 2 * 41
    assert np.isclose(lb.force.sum(), -geo.load_total)
    lx = lb.mesh.node_coords[lb.load_nodes]
    assert np.allclose(lx[:, 0], 100.0) and lx[:, 1].max() == 40.0 and lx[:, 1].min() == 35.0
    active_nodes = np.unique(lb.mesh.elem_nodes[~lb.passive])
    assert np.isin(lb.load_nodes, active_nodes).all()


def test_lbracket_solves_and_is_in_equilibrium():
    """Düz 0° laminatla tam L-braket çözümü: tepki toplamı = uygulanan yük, moment dengesi."""
    geo, lam = GeometryConfig(), LaminateConfig()
    lb = make_lbracket(geo)
    mesh = lb.mesh
    A_solid = lam.n_max * lam.t_ply * qbar(CFRP_T300_5208, 0.0)
    scale = torch.where(torch.as_tensor(lb.passive), lam.rho_min, 1.0).to(torch.float64)
    Ke = RectQ4Basis(mesh.dx, mesh.dy).stiffness(scale[:, None, None] * A_solid)
    K = Assembler(mesh.edof, mesh.n_dof).assemble(Ke)
    u = solve(K, lb.force, lb.fixed_dofs)
    r = reactions(K, u, lb.force)

    free = np.setdiff1d(np.arange(mesh.n_dof), lb.fixed_dofs)
    assert np.abs(r[free]).max() < 1e-8 * geo.load_total
    Rx, Ry = r[lb.fixed_dofs[lb.fixed_dofs % 2 == 0]].sum(), r[lb.fixed_dofs[lb.fixed_dofs % 2 == 1]].sum()
    assert abs(Rx) < 1e-8 * geo.load_total
    assert np.isclose(Ry, geo.load_total, rtol=1e-10)
    xy = mesh.node_coords
    ftot = lb.force + r
    M = np.sum(xy[:, 0] * ftot[1::2] - xy[:, 1] * ftot[0::2])
    assert abs(M) < 1e-8 * geo.load_total * geo.width
    c = lb.force @ u
    assert c > 0
