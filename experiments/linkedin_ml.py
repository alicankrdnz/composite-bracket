r"""Paylaşım görselleri (açık tema, sade: yalnız grafik + altta tek satır): kendi FEA verisiyle makine öğrenmesi (docs/ML_RAPOR.md).

Görselde yorum metni yok; yalnız grafik, eksenler, lejant ve altta kısa bir satır.
Çıktı: results/linkedin/ml_*.png ve değerler ml_*_degerleri.csv. İsteğe bağlı ilk argüman: ek kopya klasörü.
Girdi: results/ml/ (ml_degerlendir.py, ml_grafikler.py çıktıları) ve model ağırlıkları.
Çalıştır: .venv\Scripts\python experiments\linkedin_ml.py [kopya_klasörü]
"""
import csv
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import fea_check, load_dataset, sample_evaluator, split_indices, to_elements, unit_cs  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
ML, OUT = RES / "ml", RES / "linkedin"

# Tema: açık gri zemin, ince çerçeveli kutu, kesikli ızgara, ince çizgiler.
# Malzeme renkleri: karbon = koyu indigo, cam elyaf = deniz yeşili (validate_palette.js: tüm kontroller geçti,
# renk körlüğünde ΔE 25.5). Metin hiçbir zaman seri rengi taşımaz.
BG, INK, SUB, MUTED, GRID, EDGE = "#f7f8fa", "#1c2230", "#4b5468", "#7c8496", "#dfe3ea", "#b9c0cc"
COL = {"cfrp": "#34489e", "gfrp": "#16a085"}
LAYERS = {"cfrp": ["#dde2f3", "#a9b4e0", "#6b7fc6", "#2c3d8a"], "gfrp": ["#d6f0ea", "#97d8c8", "#46b59c", "#0e7a64"]}
NAME = {"cfrp": "Karbon fiber (CFRP)", "gfrp": "Cam elyaf (GFRP)"}
STYLE = {"line": 1.8, "median": 1.6, "dot": 12, "ring": 24, "ring_edge": 1.1, "grid": 0.5, "ref": 0.8,
         "fiber": 0.5, "clamp": 2.2, "grid_ls": (0, (3, 3))}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": EDGE, "axes.linewidth": 0.6,
                     "axes.labelcolor": SUB, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": True, "axes.spines.right": True,
                     "axes.facecolor": BG})


def grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=STYLE["grid"], ls=STYLE["grid_ls"])
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=BG)
    plt.close(fig)


def write_csv(name, header_row, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header_row)
        w.writerows(rows)


def read_rows():
    with open(ML / "test_sonuclari.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{k: (v if k == "material" else float(v)) for k, v in r.items()} for r in rows]


def med(rows, key, mat):
    return float(np.median([r[key] / r["c_ref"] for r in rows if r["material"] == mat]))


def draw_design(ax, ev, rho_b, cs, mat, stride=2):
    """Yerel katman sayısı (renk tonu, 1–4) + 1. katmanın fiber yönü (çizgiler); pasif bölge çerçeveli."""
    mesh = ev.problem.mesh
    r = rho_b.numpy()
    n = r.sum(1).reshape(mesh.nely, mesh.nelx)
    cmap = LinearSegmentedColormap.from_list("lay", LAYERS[mat], N=r.shape[1])
    ax.imshow(np.ma.masked_equal(n, 0), origin="lower", extent=(0, mesh.width, 0, mesh.height), cmap=cmap,
              vmin=0.5, vmax=r.shape[1] + 0.5, interpolation="nearest")
    ang = unit_cs(cs)
    th = (0.5 * torch.atan2(ang["s"][:, 0], ang["c"][:, 0])).numpy()
    xc = mesh.elem_centers
    ix, iy = np.floor(xc[:, 0] / mesh.dx), np.floor(xc[:, 1] / mesh.dy)
    m = (ix % stride == 1) & (iy % stride == 1) & (r[:, 0] > 0.5)
    d = 0.42 * stride * mesh.dx * np.stack([np.cos(th[m]), np.sin(th[m])], 1)
    ax.add_collection(LineCollection(np.stack([xc[m] - d, xc[m] + d], 1), colors=INK, lw=STYLE["fiber"], alpha=0.7,
                                     capstyle="round"))
    ax.plot([0, 100, 100, 40, 40, 0, 0], [0, 0, 40, 40, 100, 100, 0], color=EDGE, lw=0.6)
    ax.plot([0, 40], [100, 100], color=INK, lw=STYLE["clamp"])  # ankastre kenar
    ax.set_xlim(-2, 102); ax.set_ylim(-2, 104); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def caption(fig, text):
    """Görselin altındaki tek satırlık kısa açıklama (yorum yok)."""
    fig.text(0.5, 0.03, text, ha="center", va="bottom", fontsize=11.5, color=SUB)


def designs(rows):
    """Her malzemede FEA kayıplı ağın oranı medyana en yakın test örneği: optimum | klasik ağ | FEA kayıplı ağ."""
    dc, sc = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(RES / "veri", dc)
    _, _, te = split_indices(len(ds.u), sc)
    pos = {ds.meta[i]["index"]: i for i in te}
    models = {k: load_model(k, ds.passive, sc)[0] for k in ("cnn", "cnn_fizik")}
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.6), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.1, wspace=0.05, hspace=0.16)
    cols = [("opt", "FEA optimizasyonu"), ("cnn", "Sinir ağı, klasik eğitim"), ("cnn_fizik", "Sinir ağı, FEA kayıplı eğitim")]
    out = []
    for r_i, mat in enumerate(("cfrp", "gfrp")):
        rr = [x for x in rows if x["material"] == mat]
        q = np.array([x["c_cnn_fizik"] / x["c_ref"] for x in rr])
        row = rr[int(np.argmin(np.abs(q - np.median(q))))]
        i = pos[int(row["index"])]
        ev, M = sample_evaluator(dc, int(row["index"]))
        fields = {"opt": (to_elements(ds.rho[i]), to_elements(ds.cs[i]))}
        with torch.no_grad():
            for k, m in models.items():
                rp, cp, _ = m(ds.u[i:i + 1])
                fields[k] = (to_elements(rp[0]), to_elements(cp[0]))
        for c_i, (k, title) in enumerate(cols):
            c, _, rb = fea_check(ev, M, *fields[k])
            ax = axes[r_i, c_i]
            draw_design(ax, ev, rb, fields[k][1], mat)
            ratio = c / row["c_ref"]
            out.append([mat.upper(), k, round(row["phi_deg"], 1), round(row["mass_fraction"], 3), round(c, 3),
                        round(ratio, 3)])
            if r_i == 0:
                ax.set_title(title, color=INK, fontsize=11, fontweight="bold")
            ax.set_xlabel(f"c = {c:.1f} N·mm" + ("" if k == "opt" else f"  ({100 * (ratio - 1):+.1f}%)"),
                          color=SUB, fontsize=10, labelpad=2)
        y = axes[r_i, 0].get_position()
        fig.text(0.035, y.y0 + 0.5 * y.height, NAME[mat], ha="center", va="center", rotation=90, color=COL[mat],
                 fontsize=11, fontweight="bold")
    caption(fig, "Görülmemiş bir test problemi, aynı kütle: optimizasyon ~1 dk, sinir ağı 5 ms")
    save(fig, "ml_tasarimlar.png")
    return out


def test_plot(rows):
    methods = [("c_knn", "En yakın örneği\nkopyala"), ("c_cnn", "Sinir ağı,\nklasik eğitim"),
               ("c_cnn_fizik", "Sinir ağı,\nFEA kayıplı eğitim")]
    fig = plt.figure(figsize=(10, 6.6), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.2, 0.87, 0.75])
    g = np.random.default_rng(0)
    out = []
    for j, (key, _) in enumerate(methods):
        for s, mat in ((-0.18, "cfrp"), (0.18, "gfrp")):
            q = np.array([r[key] / r["c_ref"] for r in rows if r["material"] == mat])
            ax.scatter(j + s + g.uniform(-0.07, 0.07, len(q)), np.minimum(q, 1.6), s=STYLE["dot"], color=COL[mat], alpha=0.75,
                       edgecolors="none", zorder=3)
            m = float(np.median(q))
            ax.plot([j + s - 0.14, j + s + 0.14], [m, m], color=INK, lw=STYLE["median"], zorder=4, solid_capstyle="butt")
            out.append([key, mat.upper(), round(m, 4), int((q > 1.6).sum())])
    ax.axhline(1.0, color=MUTED, lw=STYLE["ref"], zorder=1)
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks(range(3), [a for _, a in methods])
    ax.tick_params(axis="x", labelsize=10.5, colors=INK, length=0, pad=8)
    ax.set_yticks([0.9, 1.0, 1.2, 1.4, 1.6], ["0.9", "1.0", "1.2", "1.4", "≥ 1.6"])
    ax.set_ylim(0.87, 1.65)
    ax.set_ylabel("esneklik / FEA optimumu")
    grid(ax, "y")
    ax.legend(handles=[Line2D([], [], color=COL["cfrp"], ls="", marker="o", ms=6, label=NAME["cfrp"]),
                       Line2D([], [], color=COL["gfrp"], ls="", marker="o", ms=6, label=NAME["gfrp"]),
                       Line2D([], [], color=INK, lw=STYLE["median"], label="medyan")],
              loc="upper right", frameon=False, fontsize=9.5, labelcolor=SUB)
    caption(fig, "100 görülmemiş test problemi · 1'in altı = optimizasyondan daha rijit")
    save(fig, "ml_test.png")
    return out


def sweep_plot(rows):
    with open(ML / "tarama.csv", encoding="utf-8") as f:
        sw = [{k: (v if k == "material" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    fig = plt.figure(figsize=(10, 6.6), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.2, 0.87, 0.75])
    out = []
    for mat in ("cfrp", "gfrp"):
        s = [x for x in sw if x["material"] == mat]
        ax.plot([x["phi_deg"] for x in s], [x["c_cnn"] for x in s], color=COL[mat], lw=STYLE["line"], zorder=3)
        t = [x for x in rows if x["material"] == mat and abs(x["mass_fraction"] - 0.225) < 0.02]
        ax.scatter([x["phi_deg"] for x in t], [x["c_ref"] for x in t], s=STYLE["ring"], facecolors=BG, edgecolors=COL[mat],
                   linewidths=STYLE["ring_edge"], zorder=4)
        out += [[mat.upper(), x["phi_deg"], round(x["c_cnn"], 3)] for x in s]
    c0 = {m: next(x["c_cnn"] for x in sw if x["material"] == m and x["phi_deg"] == 0) for m in ("cfrp", "gfrp")}
    ax.annotate("", xy=(0, c0["cfrp"] * 1.04), xytext=(0, c0["gfrp"] / 1.04),
                arrowprops=dict(arrowstyle="<->", color=SUB, lw=0.8))
    ax.text(2.5, np.sqrt(c0["cfrp"] * c0["gfrp"]), f"×{c0['gfrp'] / c0['cfrp']:.1f}", color=INK, fontsize=12,
            fontweight="bold", va="center")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlim(-63, 63)
    ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}°"))
    ax.set_xlabel("yük açısı φ")
    ax.set_ylabel("esneklik c [N·mm]")
    grid(ax)
    ax.legend(handles=[Line2D([], [], color=COL["cfrp"], lw=STYLE["line"], label=NAME["cfrp"]),
                       Line2D([], [], color=COL["gfrp"], lw=STYLE["line"], label=NAME["gfrp"]),
                       Line2D([], [], color=MUTED, ls="", marker="o", mfc=BG, ms=6, label="FEA optimumu (test)")],
              loc="lower center", frameon=False, fontsize=9.5, labelcolor=SUB, ncol=3)
    caption(fig, "Aynı kütlede karbon fiber ve cam elyaf braketin esnekliği")
    save(fig, "ml_cfrp_gfrp.png")
    return out


def angle_cost(rows):
    """Klasik eğitimli ağın hata ayrıştırması: yalnız açı hatası (gerçek topoloji + tahmini açılar) ve yalnız topoloji."""
    fig = plt.figure(figsize=(10, 6.6), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.2, 0.87, 0.75])
    parts = [("c_cnn_teta", "Yalnız fiber açısı hatası"), ("c_cnn_rho", "Yalnız şekil hatası")]
    w, out = 0.26, []
    for s, mat in ((-w / 2 - 0.01, "cfrp"), (w / 2 + 0.01, "gfrp")):
        vals = [100 * (med(rows, k, mat) - 1) for k, _ in parts]
        b = ax.bar(np.arange(len(parts)) + s, vals, w, color=COL[mat], label=NAME[mat], zorder=3)
        ax.bar_label(b, labels=[f"%{v:.1f}" for v in vals], fontsize=11.5, color=INK, padding=3, fontweight="bold")
        out += [[mat.upper(), k, round(v, 2)] for (k, _), v in zip(parts, vals)]
    ax.set_xticks(range(len(parts)), [p[1] for p in parts])
    ax.tick_params(axis="x", labelsize=11, colors=INK, length=0, pad=8)
    ax.set_ylabel("rijitlik kaybı [%]")
    ax.set_ylim(0, 28)
    grid(ax, "y")
    ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=SUB)
    caption(fig, "Aynı tahmin hatasının rijitliğe maliyeti (medyan)")
    save(fig, "ml_aci_hatasi.png")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    write_csv("ml_tasarimlar_degerleri.csv", ["malzeme", "tasarim", "phi_deg", "kutle_orani", "c_Nmm", "c/c_opt"],
              designs(rows))
    write_csv("ml_test_degerleri.csv", ["yontem", "malzeme", "medyan_c/c_opt", "1.6_ustu_ornek"], test_plot(rows))
    write_csv("ml_cfrp_gfrp_degerleri.csv", ["malzeme", "phi_deg", "c_Nmm"], sweep_plot(rows))
    write_csv("ml_aci_hatasi_degerleri.csv", ["malzeme", "bilesen", "medyan_kayip_%"], angle_cost(rows))
    names = ["ml_tasarimlar.png", "ml_test.png", "ml_cfrp_gfrp.png", "ml_aci_hatasi.png"]
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        dest.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(names, 1):
            shutil.copy(OUT / n, dest / f"{i}_{n}")
    print("yazıldı:", OUT)
