r"""Paylaşım için METİNSİZ görsel: başlık, etiket, eksen yazısı yok (yazı sonradan eklenecek)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analiz import summary_c
from kayit import R, load_run

OUT = R / "linkedin"
PARTS = OUT / "parcalar"
BAR_MODES = ("fixed0", "qi", "discrete", "continuous")
MODE_NAME = {"fixed0": "sabit 0°", "qi": "quasi-izotropik", "discrete": "ayrık θ", "continuous": "sürekli θ"}

THEME = {
    "bg": "#101418",
    "edge": "#3a4148",
    "layers": {"cfrp": ["#26525e", "#2f6f7e", "#55a7b5", "#a8dde3"],
               "gfrp": ["#4a3418", "#8a6224", "#c99a3e", "#f2d48a"]},
    "fiber": {"cfrp": "#e9f6f7", "gfrp": "#fff4da"},
    "bar": {"cfrp": "#55a7b5", "gfrp": "#d9a648"},
    "stress": LinearSegmentedColormap.from_list("tw", ["#151b22", "#3b2a5a", "#a23b72", "#f18f01", "#fde74c"]),
}


def seed_paths(mat, mode):
    if mode == "qi":
        return [R / "day4" / f"{mat}_qi.pt"]
    return [R / "day4" / f"{mat}_{mode}.pt"] + [R / "day6" / f"{mat}_{mode}_seed{s}.pt" for s in (1, 2)]


def best_seed(mat, mode):
    return min((load_run(p) for p in seed_paths(mat, mode)), key=lambda r: r.c)


def stiffness_gain(ref: str = "fixed0"):
    """g[mat][mode] = medyan c(ref) / medyan c(mod)  (aynı kütle; ref = 1). ref: "fixed0" veya "qi"."""
    c = summary_c()
    med = {(m, k): float(np.median([c[p] for p in seed_paths(m, k)])) for m in ("cfrp", "gfrp") for k in BAR_MODES}
    return {m: {k: med[(m, ref)] / med[(m, k)] for k in BAR_MODES} for m in ("cfrp", "gfrp")}


def frame(ax, mesh):
    W, H = mesh.width, mesh.height
    ax.add_patch(Polygon([(0, 0), (W, 0), (W, 40), (40, 40), (40, H), (0, H)], closed=True, fill=False,
                         ec=THEME["edge"], lw=0.8))
    ax.set_xlim(-1, W + 1); ax.set_ylim(-1, H + 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)


def draw_design(ax, run, mat, stride=3):
    """Yerel katman sayısı (renk tonu) + 1. katmanın fiber yönü (çizgiler)."""
    mesh = run.ev.problem.mesh
    r = run.rho.numpy()
    n = r.sum(1).reshape(mesh.nely, mesh.nelx)
    cmap = LinearSegmentedColormap.from_list("lay", THEME["layers"][mat], N=r.shape[1])
    ax.imshow(np.ma.masked_equal(n, 0), origin="lower", extent=(0, mesh.width, 0, mesh.height),
              cmap=cmap, vmin=0.5, vmax=r.shape[1] + 0.5, interpolation="nearest")
    th = run.ev.layer_theta(run.rho, run.ang)
    if th is not None:
        th = th.numpy()[:, 0]
        xc = mesh.elem_centers
        ix, iy = np.floor(xc[:, 0] / mesh.dx), np.floor(xc[:, 1] / mesh.dy)
        m = (ix % stride == 1) & (iy % stride == 1) & (r[:, 0] > 0.5)
        dd = 0.42 * stride * mesh.dx * np.stack([np.cos(th[m]), np.sin(th[m])], 1)
        ax.add_collection(LineCollection(np.stack([xc[m] - dd, xc[m] + dd], 1), colors=THEME["fiber"][mat],
                                         lw=0.7, alpha=0.9, capstyle="round"))
    frame(ax, mesh)


def draw_bars(ax, gain, ref_line: bool = False):
    w, gap = 0.36, 0.05
    if ref_line:
        ax.axhline(1.0, color="#8b949e", lw=1.0, ls=(0, (4, 4)), zorder=0)
    for i, mode in enumerate(BAR_MODES):
        for j, mat in enumerate(("cfrp", "gfrp")):
            ax.bar(i + (j - 0.5) * (w + gap), gain[mat][mode], width=w, color=THEME["bar"][mat], lw=0)
    ax.axhline(0, color=THEME["edge"], lw=1.0)
    ax.set_xlim(-0.6, len(BAR_MODES) - 0.4)
    ax.set_ylim(0, max(max(g.values()) for g in gain.values()) * 1.05)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)


def draw_stress(ax, run):
    mesh = run.ev.problem.mesh
    filled = run.rho.numpy()[:, 0] > 0.5
    S = np.ma.masked_where(~filled, run.S).reshape(mesh.nely, mesh.nelx)
    ax.imshow(S, origin="lower", extent=(0, mesh.width, 0, mesh.height), cmap=THEME["stress"],
              vmin=0, vmax=float(np.quantile(run.S[filled], 0.99)), interpolation="nearest")
    frame(ax, mesh)


def learning_curves():
    """Sürekli θ koşularının iterasyon başına compliance'ı (3 tohum × 2 malzeme) ve sabit 0° referansı."""
    c = summary_c()
    curves = {f"{m}_tohum{s}": np.asarray(torch.load(p, weights_only=False)["history"]["compliance"])
              for m in ("cfrp", "gfrp") for s, p in enumerate(seed_paths(m, "continuous"))}
    ref = {m: float(np.median([c[p] for p in seed_paths(m, "fixed0")])) for m in ("cfrp", "gfrp")}
    return {"egriler": curves, "referans": ref}


def draw_learning(ax, curves):
    """Log ölçekli c(iterasyon): ince çizgi = bir tohum; kesikli yatay çizgi = aynı malzemenin sabit 0° tasarımı."""
    for k, y in curves["egriler"].items():
        ax.semilogy(y, color=THEME["bar"][k[:4]], lw=1.6, alpha=0.9, solid_capstyle="round")
    for m, v in curves["referans"].items():
        ax.axhline(v, color=THEME["bar"][m], lw=1.0, ls=(0, (4, 4)), alpha=0.6)
    ax.set_xlim(0, max(len(y) for y in curves["egriler"].values()) - 1)
    ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()
    ax.set_facecolor("none")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(THEME["edge"])


TEXT = {"color": "#c9d1d9", "fontsize": 9}
TICK = {"colors": "#8b949e", "labelsize": 8, "length": 3, "width": 0.6}


def label_design(ax, xlabel=True, ylabel=True):
    ax.set_xticks([0, 40, 100]); ax.set_yticks([0, 40, 100])
    ax.tick_params(**TICK)
    if xlabel:
        ax.set_xlabel("x [mm]", **TEXT)
    else:
        ax.set_xticklabels([])
    if ylabel:
        ax.set_ylabel("y [mm]", **TEXT)
    else:
        ax.set_yticklabels([])


def style_colorbar(cb, label):
    cb.outline.set_visible(False)
    cb.ax.tick_params(**TICK)
    cb.set_label(label, **TEXT)


def legend(ax, handles, loc="upper left", anchor=None):
    return ax.legend(handles=handles, frameon=False, fontsize=8.5, loc=loc, bbox_to_anchor=anchor,
                     labelcolor=TEXT["color"])


def label_bars(ax, ref: str = "fixed0"):
    from matplotlib.patches import Patch
    ax.set_xticks(range(len(BAR_MODES)), [MODE_NAME[k] for k in BAR_MODES])
    step = 0.5 if ref == "qi" else 1.0
    ax.set_ylim(0, step * np.ceil(ax.get_ylim()[1] / step))
    ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1e-9, step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.tick_params(**TICK)
    ax.tick_params(axis="x", labelsize=9, colors=TEXT["color"], length=0)
    ax.grid(axis="y", color="#262c33", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("fiber stratejisi", **TEXT)
    ax.set_ylabel(f"rijitlik  c({MODE_NAME[ref]}) / c", **TEXT)
    legend(ax, [Patch(color=THEME["bar"]["cfrp"], label="CFRP"), Patch(color=THEME["bar"]["gfrp"], label="GFRP")])


def label_learning(ax):
    from matplotlib.lines import Line2D
    ax.set_yticks([50, 100, 200, 500, 1000])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([0, 25, 50, 100, 200, 300, 399])
    ax.tick_params(**TICK)
    ax.spines["left"].set_visible(True); ax.spines["left"].set_color(THEME["edge"])
    ax.set_xlabel("iterasyon", **TEXT)
    ax.set_ylabel("compliance c [N·mm], log  (düşük = daha rijit)", **TEXT)
    legend(ax, [Line2D([], [], color=THEME["bar"]["cfrp"], lw=1.6, label="CFRP (3 tohum)"),
                Line2D([], [], color=THEME["bar"]["gfrp"], lw=1.6, label="GFRP (3 tohum)"),
                Line2D([], [], color="#8b949e", lw=1.0, ls=(0, (4, 4)), label="sabit 0° referansı")],
           loc="lower right", anchor=(1.0, 0.2))


def save_part(name, draw, size):
    fig = plt.figure(figsize=size, dpi=300)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    draw(ax)
    fig.savefig(PARTS / f"{name}.png", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    PARTS.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        designs = [("tasarim_cfrp_sabit0", best_seed("cfrp", "fixed0"), "cfrp"),
                   ("tasarim_cfrp_optimize", best_seed("cfrp", "continuous"), "cfrp"),
                   ("tasarim_gfrp_optimize", best_seed("gfrp", "continuous"), "gfrp")]
        tw = load_run(R / "day6" / "cfrp_continuous_tsaiwu.pt")
    gain = stiffness_gain()
    for m in gain:
        print(m, {k: round(v, 2) for k, v in gain[m].items()})

    fig = plt.figure(figsize=(8, 8), dpi=200, facecolor=THEME["bg"])
    cells = [(0.03, 0.51), (0.51, 0.51), (0.03, 0.03), (0.51, 0.03)]
    for (x, y), (_, run, mat) in zip(cells, designs):
        draw_design(fig.add_axes([x, y, 0.46, 0.46]), run, mat)
    draw_stress(fig.add_axes([*cells[3], 0.46, 0.46]), tw)
    fig.savefig(OUT / "tasarimlar.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    draw_bars(fig.add_axes([0.06, 0.08, 0.88, 0.84]), gain)
    fig.savefig(OUT / "grafik_rijitlik.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)

    curves = learning_curves()
    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    draw_learning(fig.add_axes([0.06, 0.08, 0.88, 0.84]), curves)
    fig.savefig(OUT / "grafik_ogrenme.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)
    save_part("ogrenme_egrisi", lambda ax: draw_learning(ax, curves), (6, 4))

    with (OUT / "grafik_rijitlik_degerleri.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sira", "mod", "cfrp_kazanc", "gfrp_kazanc", "cfrp_c_medyan_Nmm", "gfrp_c_medyan_Nmm"])
        cmed = summary_c()
        for i, k in enumerate(BAR_MODES, 1):
            meds = [float(np.median([cmed[p] for p in seed_paths(m, k)])) for m in ("cfrp", "gfrp")]
            w.writerow([i, MODE_NAME[k], f"{gain['cfrp'][k]:.3f}", f"{gain['gfrp'][k]:.3f}",
                        f"{meds[0]:.2f}", f"{meds[1]:.2f}"])
    with (OUT / "grafik_ogrenme_degerleri.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        keys = list(curves["egriler"])
        w.writerow(["iterasyon"] + [f"c_{k}_Nmm" for k in keys])
        for i in range(len(curves["egriler"][keys[0]])):
            w.writerow([i] + [f"{curves['egriler'][k][i]:.4f}" for k in keys])
    for m, v in curves["referans"].items():
        print(f"öğrenme eğrisi referans (sabit 0° medyan c) {m}: {v:.2f}")

    fig = plt.figure(figsize=(8, 7.6), dpi=200, facecolor=THEME["bg"])
    pw, ph = 0.38, 0.38 * 8 / 7.6
    cells = [(0.09, 0.53), (0.50, 0.53), (0.09, 0.08), (0.50, 0.08)]
    axes = []
    for (x, y), (_, run, mat) in zip(cells, designs):
        axes.append(fig.add_axes([x, y, pw, ph]))
        draw_design(axes[-1], run, mat)
    axes.append(fig.add_axes([*cells[3], pw, ph]))
    draw_stress(axes[-1], tw)
    titles = ("CFRP: fiberler sabit 0°", "CFRP: fiber yönü optimize", "GFRP: fiber yönü optimize",
              "CFRP, Tsai-Wu kısıtlı tasarım: hasar indeksi")
    for i, ax in enumerate(axes):
        label_design(ax, xlabel=i >= 2, ylabel=i % 2 == 0)
        ax.set_title(titles[i], color=TEXT["color"], fontsize=9.5, pad=6)
    sm = plt.cm.ScalarMappable(cmap=THEME["stress"], norm=plt.Normalize(0, axes[3].images[0].get_clim()[1]))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.895, 0.08, 0.012, ph]))
    style_colorbar(cb, "Tsai-Wu S = 1/R")
    fig.savefig(OUT / "tasarimlar_eksenli.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    ax = fig.add_axes([0.11, 0.13, 0.85, 0.80])
    draw_bars(ax, gain)
    label_bars(ax)
    fig.savefig(OUT / "grafik_rijitlik_eksenli.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)

    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.80])
    draw_learning(ax, curves)
    label_learning(ax)
    fig.savefig(OUT / "grafik_ogrenme_eksenli.png", dpi=200, facecolor=THEME["bg"])
    plt.close(fig)

    for name, run, mat in designs:
        save_part(name, lambda ax, r=run, m=mat: draw_design(ax, r, m), (5, 5))
    save_part("rijitlik_cubuklari", lambda ax: draw_bars(ax, gain), (6, 4))

    gain_qi = stiffness_gain("qi")
    for m in gain_qi:
        print("QI referansı", m, {k: round(v, 3) for k, v in gain_qi[m].items()})
    for lab in (False, True):
        fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
        ax = fig.add_axes([0.11, 0.13, 0.85, 0.80] if lab else [0.06, 0.08, 0.88, 0.84])
        draw_bars(ax, gain_qi, ref_line=True)
        if lab:
            label_bars(ax, "qi")
        fig.savefig(OUT / ("grafik_rijitlik_qi" + ("_eksenli" if lab else "") + ".png"), dpi=200,
                    facecolor=THEME["bg"])
        plt.close(fig)
    save_part("rijitlik_cubuklari_qi", lambda ax: draw_bars(ax, gain_qi, ref_line=True), (6, 4))
    with (OUT / "grafik_rijitlik_qi_degerleri.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sira", "mod", "cfrp_c_QI_bolu_c", "gfrp_c_QI_bolu_c"])
        for i, k in enumerate(BAR_MODES, 1):
            w.writerow([i, MODE_NAME[k], f"{gain_qi['cfrp'][k]:.3f}", f"{gain_qi['gfrp'][k]:.3f}"])
    save_part("tsai_wu_alani", lambda ax: draw_stress(ax, tw), (5, 5))
    print("yazıldı:", OUT)
