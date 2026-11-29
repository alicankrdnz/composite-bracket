"""Global montaj ve sınır koşullu lineer çözüm.

Adjoint: K u = f, g = ∂L/∂u  ⇒  Kᵀ λ = g,  ∂L/∂K_e = −λ_e u_eᵀ,  ∂L/∂f = λ.
K simetrik olduğundan forward'daki LU faktörü tekrar kullanılır.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from .config import DTYPE


class Assembler:
    def __init__(self, edof: np.ndarray, n_dof: int):
        edof = np.asarray(edof, dtype=np.int64)
        self.edof = edof
        self.n_dof = n_dof
        self.iK = np.repeat(edof, 8, axis=1).ravel()
        self.jK = np.tile(edof, (1, 8)).ravel()

    def assemble(self, Ke: torch.Tensor | np.ndarray) -> sp.csc_matrix:
        vals = Ke.detach().cpu().numpy() if isinstance(Ke, torch.Tensor) else np.asarray(Ke)
        K = sp.coo_matrix((vals.ravel(), (self.iK, self.jK)), shape=(self.n_dof, self.n_dof))
        return K.tocsc()


def solve(K: sp.spmatrix, f: np.ndarray, fixed_dofs: np.ndarray,
          u_fixed: np.ndarray | None = None) -> np.ndarray:
    """K u = f'yi öngörülen DOF'larla çöz, tam u vektörünü döndür."""
    n = K.shape[0]
    fixed = np.asarray(fixed_dofs, dtype=np.int64)
    free = np.setdiff1d(np.arange(n), fixed)
    u = np.zeros(n)
    if u_fixed is not None:
        u[fixed] = u_fixed
    K = K.tocsr()
    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return u


def reactions(K: sp.spmatrix, u: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Tepki kuvvetleri r = K u − f (serbest DOF'larda ≈ 0 olmalı)."""
    return K @ u - f


class FEModel:
    """Sabit mesh + homojen Dirichlet BC + yük. K_e → u diferansiyellenebilir."""

    def __init__(self, edof: np.ndarray, n_dof: int, fixed_dofs: np.ndarray,
                 force: np.ndarray | torch.Tensor):
        self.edof = np.asarray(edof, dtype=np.int64)
        self.n_dof = n_dof
        self.fixed = np.asarray(fixed_dofs, dtype=np.int64)
        self.free = np.setdiff1d(np.arange(n_dof), self.fixed)
        self.force = torch.as_tensor(np.asarray(force, dtype=np.float64), dtype=DTYPE)

        asm = Assembler(self.edof, n_dof)
        to_free = -np.ones(n_dof, dtype=np.int64)
        to_free[self.free] = np.arange(len(self.free))
        r, c = to_free[asm.iK], to_free[asm.jK]
        self._keep = (r >= 0) & (c >= 0)
        self._iKf, self._jKf = r[self._keep], c[self._keep]

    def reduced_stiffness(self, Ke: torch.Tensor) -> sp.csc_matrix:
        vals = Ke.detach().cpu().numpy().ravel()[self._keep]
        nf = len(self.free)
        return sp.coo_matrix((vals, (self._iKf, self._jKf)), shape=(nf, nf)).tocsc()

    def solve(self, Ke: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        return LinearSolve.apply(Ke, self.force if f is None else f, self)

    def compliance(self, Ke: torch.Tensor) -> torch.Tensor:
        return self.force @ self.solve(Ke)


class LinearSolve(torch.autograd.Function):
    """u = K(K_e)⁻¹ f, backward: adjoint (modül docstring'i)."""

    @staticmethod
    def forward(ctx, Ke: torch.Tensor, f: torch.Tensor, model: FEModel) -> torch.Tensor:
        lu = spla.splu(model.reduced_stiffness(Ke), permc_spec="MMD_AT_PLUS_A")
        f_np = f.detach().cpu().numpy()
        u = np.zeros(model.n_dof)
        u[model.free] = lu.solve(f_np[model.free])
        ctx.lu, ctx.u, ctx.model = lu, u, model
        return torch.from_numpy(u.copy())

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        model, u = ctx.model, ctx.u
        g = grad_u.detach().cpu().numpy()
        lam = np.zeros(model.n_dof)
        lam[model.free] = ctx.lu.solve(np.ascontiguousarray(g[model.free]), trans="T")
        grad_Ke = grad_f = None
        if ctx.needs_input_grad[0]:
            lam_e, u_e = lam[model.edof], u[model.edof]
            grad_Ke = torch.from_numpy(-lam_e[:, :, None] * u_e[:, None, :])
        if ctx.needs_input_grad[1]:
            grad_f = torch.from_numpy(lam)
        return grad_Ke, grad_f, None
