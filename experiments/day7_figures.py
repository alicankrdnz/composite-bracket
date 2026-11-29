"""Gün 7: rapor grafikleri → experiments/results/day7/"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import MATERIALS, ProjectConfig
from cfao.failure import failure_report
from cfao.mesh import make_lbracket
from cfao.optimize import DesignEvaluator

R = Path(__file__).resolve().parent / "results"
OUT = R / "day7"
CORNER = (40.0, 40.0)
MODES = ("continuous", "discrete", "fixed0", "qi")
MODE_TR = {"continuous": "sürekli θ", "discrete": "ayrık (DMO)", "fixed0": "sabit 0°", "qi": "quasi-izotropik"}
MAT_COLOR = {"cfrp": "#2a78d6", "gfrp": "#eb6834"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e0"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10})


def case_path(mat, mode, seed):
    return R / "day4" / f"{mat}_{mode}.pt" if seed == 0 else R / "day6" / f"{mat}_{mode}_seed{seed}.pt"


def all_c():
    """(malzeme, mod) → {tohum: c_keskin}  (Gün 4 = tohum 0, Gün 6 tohum koşuları)."""
    cs = {}
    for r in json.loads((R / "day4" / "ozet.json").read_text(encoding="utf-8")):
        cs.setdefault((r["malzeme"], r["mod"]), {})[0] = r["c_keskin"]
    for r in json.loads((R / "day6" / "tohumlar.json").read_text(encoding="utf-8")):
        cs.setdefault((r["malzeme"], r["mod"]), {})[r["seed"]] = r["c_keskin"]
    return cs


def analyze(path: Path, mat: str, mode: str):
    """Keskin tasarımı yükle, NN'siz FEA: (ev, rho, ang, c, S_el)."""
    d = torch.load(path, weights_only=False)
    cfg = ProjectConfig(material_key=mat)
    ev = DesignEvaluator(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, mode)
    with torch.no_grad():
        c, u = ev.compliance(d["rho_sharp"], d["ang_sharp"], 1.0)
    S = None
    if mode != "qi":
        _, S = failure_report(ev, d["rho_sharp"], d["ang_sharp"], u, CORNER,
                              cfg.stress.corner_radius, cfg.stress.exclude_load_radius)
    return ev, d["rho_sharp"], d["ang_sharp"], c.item(), S


def outline(ax, geo):
    W, H, cw, ch = geo.width, geo.height, geo.cutout_w, geo.cutout_h
    ax.add_patch(Polygon([(0, 0), (W, 0), (W, H - ch), (W - cw, H - ch), (W - cw, H), (0, H)],
                         closed=True, fill=False, ec=MUTED, lw=0.6))
    ax.set_xlim(-2, W + 2); ax.set_ylim(-2, H + 2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def thickness_with_fibers(ax, ev, rho, ang, stride=3):
    """Gri: yerel katman sayısı Σρ_k. Çizgiler: 1. katmanın fiber yönü (varsa)."""
    mesh = ev.problem.mesh
    r = rho.numpy()
    n = r.sum(1).reshape(mesh.nely, mesh.nelx)
    im = ax.imshow(np.ma.masked_equal(n, 0), origin="lower", extent=(0, mesh.width, 0, mesh.height),
                   cmap="Greys", vmin=0, vmax=r.shape[1] + 0.8)
    theta = ev.layer_theta(rho, ang)
    if theta is not None:
        th = theta.numpy()[:, 0]
        xc = mesh.elem_centers
        ix, iy = np.floor(xc[:, 0] / mesh.dx), np.floor(xc[:, 1] / mesh.dy)
        m = (ix % stride == 1) & (iy % stride == 1) & (r[:, 0] > 0.5)
        d = 0.45 * stride * mesh.dx * np.stack([np.cos(th[m]), np.sin(th[m])], 1)
        ax.add_collection(LineCollection(np.stack([xc[m] - d, xc[m] + d], 1), colors="#0d366b", lw=0.7))
    outline(ax, ProjectConfig().geometry)
    return im


def s_field(ax, ev, rho, S, vmax=2.0):
    mesh = ev.problem.mesh
    f = np.ma.masked_where(rho.numpy()[:, 0] < 0.5, S).reshape(mesh.nely, mesh.nelx)
    im = ax.imshow(f, origin="lower", extent=(0, mesh.width, 0, mesh.height), cmap="inferno",
                   vmin=0, vmax=vmax)
    outline(ax, ProjectConfig().geometry)
    return im


def fig_problem():
    cfg = ProjectConfig()
    geo, prob = cfg.geometry, make_lbracket(cfg.geometry)
    mesh = prob.mesh
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    act = np.where(prob.passive, np.nan, 1.0).reshape(mesh.nely, mesh.nelx)
    ax.imshow(act, origin="lower", extent=(0, mesh.width, 0, mesh.height), cmap="Greys", vmin=0, vmax=6)
    outline(ax, geo)
    fixed_nodes = np.unique(np.asarray(prob.fixed_dofs) // 2)
    fx = mesh.node_coords[fixed_nodes]
    ax.plot(fx[:, 0], fx[:, 1], color=INK, lw=3)
    for x in np.linspace(fx[:, 0].min(), fx[:, 0].max(), 9):
        ax.plot([x, x + 3], [geo.height, geo.height + 3], color=INK, lw=0.8)
    ln = mesh.node_coords[prob.load_nodes]
    for x, y in ln:
        ax.annotate("", xy=(x + 1, y), xytext=(x + 1, y + 9),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.text(geo.width + 3, ln[:, 1].max() + 10, f"F = {geo.load_total:g} N\n({len(ln)} düğüm)",
            ha="right", va="bottom", color=INK, fontsize=8)
    ax.add_patch(Circle(CORNER, cfg.stress.corner_radius, fill=False, ls="--", ec=MAT_COLOR["gfrp"], lw=1))
    ax.text(CORNER[0] + 9, CORNER[1] + 9, "iç köşe\n(r = 10 mm)", color=INK, fontsize=8)
    ax.text(20, 103.5, "ankastre", ha="center", va="bottom", color=INK, fontsize=8)
    ax.text(50, -1.5, f"{geo.width:g} mm", ha="center", va="top", color=MUTED, fontsize=8)
    ax.text(-1.5, 50, f"{geo.height:g} mm", ha="right", va="center", rotation=90, color=MUTED, fontsize=8)
    ax.set_xlim(-8, geo.width + 6); ax.set_ylim(-8, geo.height + 8)
    ax.set_title(f"Tasarım alanı ({geo.nelx}×{geo.nely} Q4, kesik bölge pasif)", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "sekil1_problem.png", dpi=200)
    plt.close(fig)


def fig_designs(cs):
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.0))
    for i, mat in enumerate(("cfrp", "gfrp")):
        for j, mode in enumerate(MODES):
            seeds = cs[(mat, mode)]
            best = min(seeds, key=seeds.get)
            ev, rho, ang, c, _ = analyze(case_path(mat, mode, best), mat, mode)
            assert abs(c - seeds[best]) / seeds[best] < 1e-8, "yeniden analiz kayıtlı c ile uyuşmuyor"
            im = thickness_with_fibers(axes[i, j], ev, rho, ang)
            axes[i, j].set_title(f"{MODE_TR[mode]}  (tohum {best})\nc = {c:.4g} N·mm", color=INK)
        axes[i, 0].text(-14, 50, MATERIALS[mat].name, rotation=90, va="center", ha="center",
                        fontsize=11, color=INK)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, ticks=range(5))
    cb.set_label("yerel katman sayısı Σρ_k (keskin)")
    fig.suptitle("Keskin tasarımlar, aynı kütle M*. Çizgiler: 1. katman fiber yönü "
                 "(QI'de açı tasarım değişkeni değil)", color=INK)
    fig.savefig(OUT / "sekil4_tasarimlar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_tsaiwu():
    sf = ProjectConfig().stress.safety_factor
    cols = [("cfrp", R / "day4" / "cfrp_continuous.pt", "compliance-only"),
            ("cfrp", R / "day6" / "cfrp_continuous_tsaiwu.pt", "Tsai-Wu kısıtlı"),
            ("gfrp", R / "day4" / "gfrp_continuous.pt", "compliance-only"),
            ("gfrp", R / "day6" / "gfrp_continuous_tsaiwu.pt", "Tsai-Wu kısıtlı")]
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.0))
    for j, (mat, path, label) in enumerate(cols):
        ev, rho, ang, c, S = analyze(path, mat, "continuous")
        im0 = thickness_with_fibers(axes[0, j], ev, rho, ang)
        axes[0, j].set_title(f"{mat.upper()}, {label}\nc = {c:.4g} N·mm", color=INK)
        im1 = s_field(axes[1, j], ev, rho, S)
        fr, _ = failure_report(ev, rho, ang, ev.compliance(rho, ang, 1.0)[1], CORNER,
                               ProjectConfig().stress.corner_radius, ProjectConfig().stress.exclude_load_radius)
        kx, ky = fr["kritik_xy"]
        axes[1, j].plot(kx, ky, marker="o", ms=9, mfc="none", mec="#1baf7a", mew=1.6)
        ok = sf * fr["S_max"] <= 1.0 + 1e-3
        axes[1, j].set_title(f"S_max = {fr['S_max']:.2f}\nSF·S = {sf * fr['S_max']:.2f} "
                             f"({'sağlandı' if ok else 'SAĞLANMADI'})", color=INK, fontsize=9)
    fig.colorbar(im0, ax=axes[0, :], fraction=0.02, pad=0.01, ticks=range(5)).set_label("Σρ_k")
    cb = fig.colorbar(im1, ax=axes[1, :], fraction=0.02, pad=0.01, extend="max")
    cb.set_label("S = 1/R (Tsai-Wu, SF'siz)")
    cb.ax.axhline(1 / sf, color="#1baf7a", lw=1.5)
    fig.suptitle(f"Tsai-Wu kısıtının etkisi (sürekli θ, tohum 0)\nDaire: kısıt bölgesindeki kritik eleman; "
                 f"renk çubuğundaki çizgi: izin verilen S = 1/SF = {1 / sf:.2f}", color=INK)
    fig.savefig(OUT / "sekil6_tsaiwu.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    cs = all_c()
    fig_problem()
    fig_designs(cs)
    with torch.no_grad():
        fig_tsaiwu()
    print("yazıldı:", *sorted(p.name for p in OUT.glob("*.png")))
