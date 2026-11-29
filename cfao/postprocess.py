"""Son işlem (SPEC §8): keskinleştirme, NN'siz saf FEA yeniden analizi, grafikler."""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from .optimize import DesignEvaluator, OptimResult


@dataclass
class SharpReport:
    compliance_gray: float
    compliance_sharp: float
    mass_gray: float
    mass_sharp: float
    target_mass: float
    rho_sharp: torch.Tensor
    ang_sharp: dict
    u_sharp: np.ndarray


def sharpen(rho: torch.Tensor, ang: dict, threshold: float = 0.5):
    """Eşikleme. Kümülatif çarpım yapısı sayesinde ikili ρ de sıralı kalır (ρ_k+1 ≤ ρ_k)."""
    rho_b = (rho > threshold).to(rho.dtype)
    ang_b = dict(ang)
    if "w" in ang:
        ang_b["w"] = torch.nn.functional.one_hot(ang["w"].argmax(-1), ang["w"].shape[-1]).to(rho.dtype)
    return rho_b, ang_b


def reanalyze(res: OptimResult, threshold: float = 0.5) -> SharpReport:
    """Keskin tasarımın NN'siz saf FEA analizi."""
    ev: DesignEvaluator = res.evaluator
    with torch.no_grad():
        p_final = res.history.p[-1]
        c_gray, _ = ev.compliance(res.rho, res.ang, p_final, p_w=res.history.p_w[-1])
        rho_b, ang_b = sharpen(res.rho, res.ang, threshold)
        c_sharp, u = ev.compliance(rho_b, ang_b, 1.0, p_w=1.0)
        return SharpReport(c_gray.item(), c_sharp.item(), ev.mass(res.rho).item(),
                           ev.mass(rho_b).item(), res.target_mass, rho_b, ang_b, u.numpy())


def element_strains(ev: DesignEvaluator, u: np.ndarray) -> torch.Tensor:
    """Eleman merkezinde ε = B0 u_e, (ne, 3)."""
    return torch.einsum("ij,ej->ei", ev.basis.B_center, torch.as_tensor(u[ev.problem.mesh.edof]))


def alignment_field(ev: DesignEvaluator, rho_bin: torch.Tensor, u: np.ndarray, ang: dict):
    """Eleman/katman başına fiber–asal gerilme açı farkı d ∈ [0, π/2] ve enerji ağırlığı w."""
    theta = ev.layer_theta(rho_bin, ang)
    if theta is None:
        return None
    with torch.no_grad():
        eps = element_strains(ev, u)
        sig = torch.einsum("ekij,ej->eki", ev.layer_qbar(rho_bin, ang), eps)
        sx, sy, txy = sig[..., 0], sig[..., 1], sig[..., 2]
        phi = 0.5 * torch.atan2(2 * txy, sx - sy)
        mean, rad = 0.5 * (sx + sy), torch.sqrt((0.5 * (sx - sy)) ** 2 + txy ** 2)
        phi = torch.where((mean - rad).abs() > (mean + rad).abs(), phi + np.pi / 2, phi)
        d = torch.remainder(theta - phi, np.pi)
        d = torch.minimum(d, np.pi - d)
        w = (sig * eps[:, None, :]).sum(-1) * rho_bin
        return d, w


def principal_alignment(res: OptimResult, rho_bin: torch.Tensor, u: np.ndarray,
                        ang: dict | None = None) -> float:
    """Fiber–asal gerilme hizalanması: enerji ağırlıklı ortalama açı farkı (derece).
    Ayrıntı: alignment_field.
    """
    out = alignment_field(res.evaluator, rho_bin, u, res.ang if ang is None else ang)
    if out is None:
        return float("nan")
    d, w = out
    return float(np.degrees((w * d).sum().item() / w.sum().item()))


def plot_design(res: OptimResult, rho: torch.Tensor, path, title: str = "", stride: int = 2,
                ang: dict | None = None, field: np.ndarray | None = None, field_label: str = ""):
    """Sol: yerel katman sayısı Σ_k ρ_k (veya verilen alan). Sağda katman başına fiber yönü."""
    ev = res.evaluator
    mesh = ev.problem.mesh
    ang = res.ang if ang is None else ang
    K = rho.shape[1]
    theta = ev.layer_theta(rho, ang)
    theta = None if theta is None else theta.detach().numpy()
    r = rho.detach().numpy()
    ext = (0, mesh.width, 0, mesh.height)

    n_extra = 1 if field is not None else 0
    ncol = K + 1 + n_extra
    fig, axes = plt.subplots(1, ncol, figsize=(3.2 * ncol, 3.2 * mesh.height / mesh.width + 0.9))
    count = r.sum(1).reshape(mesh.nely, mesh.nelx)
    im = axes[0].imshow(count, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=K)
    axes[0].set_title("katman sayısı Σρ_k")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    if field is not None:
        f = np.ma.masked_where(r[:, 0] < 0.5, field).reshape(mesh.nely, mesh.nelx)
        im = axes[1].imshow(f, origin="lower", extent=ext, cmap="inferno")
        axes[1].set_title(field_label)
        fig.colorbar(im, ax=axes[1], fraction=0.046)

    xc = mesh.elem_centers
    ex, ey = xc[:, 0] / mesh.dx, xc[:, 1] / mesh.dy
    sel = (np.floor(ex) % stride == 0) & (np.floor(ey) % stride == 0)
    half = 0.45 * stride * mesh.dx
    for k in range(K):
        ax = axes[k + 1 + n_extra]
        ax.imshow(r[:, k].reshape(mesh.nely, mesh.nelx), origin="lower", extent=ext,
                  cmap="Blues", vmin=0, vmax=1, alpha=0.5)
        if theta is not None:
            m = sel & (r[:, k] > 0.5)
            d = np.stack([np.cos(theta[m, k]), np.sin(theta[m, k])], 1) * half
            ax.add_collection(LineCollection(np.stack([xc[m] - d, xc[m] + d], 1), colors="k", linewidths=0.6))
        ax.set_title(f"katman {k + 1}" + (": fiber yönü" if theta is not None else " (QI)"))
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(0, mesh.width)
        ax.set_ylim(0, mesh.height)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(res: OptimResult, path, title: str = ""):
    h = res.history
    extra = [k for k in h.extra if k.startswith("G_")]
    n = 3 + (1 if extra else 0)
    fig, ax = plt.subplots(1, n, figsize=(4 * n, 3.2))
    ax[0].semilogy(h.compliance); ax[0].set_title("compliance c [N·mm]")
    ax[1].plot(h.mass_ratio); ax[1].axhline(1.0, color="k", lw=0.5); ax[1].set_title("M / M*")
    ax[2].plot(h.gray, label="grilik ρ"); ax[2].plot(np.array(h.p) / max(h.p), label="p / p_max")
    if any(h.angle_gray):
        ax[2].plot(h.angle_gray, label="açı grilik"); ax[2].plot(h.temperature, label="T")
    ax[2].legend(fontsize=7); ax[2].set_title("continuation")
    if extra:
        for k in extra:
            ax[3].semilogy(h.extra[k], label=k)
        ax[3].axhline(1.0, color="k", lw=0.5); ax[3].legend(fontsize=7); ax[3].set_title("Tsai-Wu ölçüsü")
    for a in ax:
        a.set_xlabel("iterasyon"); a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
