r"""Paylaşım görselleri (açık tema, başlıklı ve açıklamalı): kendi FEA verisiyle makine öğrenmesi (docs/ML_RAPOR.md).

Her grafik kendini anlatır: başlık = ana mesaj, alt başlık = ne ölçüldü, notlar ve kaynak satırı.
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
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import fea_check, load_dataset, sample_evaluator, split_indices, to_elements, unit_cs  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
ML, OUT = RES / "ml", RES / "linkedin"

# Açık tema. Malzeme renkleri raporla aynı (CFRP mavi, GFRP turuncu); metin hiçbir zaman seri rengi taşımaz.
BG, INK, SUB, MUTED, GRID, EDGE = "#ffffff", "#1d2329", "#4a535c", "#7a838c", "#e6e8eb", "#c4c9ce"
COL = {"cfrp": "#2a78d6", "gfrp": "#eb6834"}
LAYERS = {"cfrp": ["#d4e5f8", "#9cc3ee", "#5b9be0", "#1f5fae"], "gfrp": ["#fbe1d3", "#f6b896", "#ee8555", "#b84a17"]}
NAME = {"cfrp": "Karbon fiber (CFRP)", "gfrp": "Cam elyaf (GFRP)"}
SOURCE = "Kaynak: kendi FEA çözücüm (Q4 ortotropik membran, 50×50) · 1000 optimum tasarım · 100 görülmemiş test problemi"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": EDGE, "axes.labelcolor": SUB,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def header(fig, title, subtitle):
    fig.text(0.04, 0.965, title, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.905, subtitle, ha="left", va="top", fontsize=10.5, color=SUB, linespacing=1.4)


def footer(fig, extra=""):
    fig.text(0.04, 0.022, (extra + "\n" if extra else "") + SOURCE, ha="left", va="bottom", fontsize=8,
             color=MUTED, linespacing=1.5)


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
    ax.add_collection(LineCollection(np.stack([xc[m] - d, xc[m] + d], 1), colors=INK, lw=0.6, alpha=0.75,
                                     capstyle="round"))
    ax.plot([0, 100, 100, 40, 40, 0, 0], [0, 0, 40, 40, 100, 100, 0], color=EDGE, lw=0.8)
    ax.plot([0, 40], [100, 100], color=INK, lw=3)  # ankastre kenar
    ax.set_xlim(-2, 102); ax.set_ylim(-2, 104); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def designs(rows):
    """Her malzemede FEA kayıplı ağın oranı medyana en yakın test örneği: optimum | klasik ağ | FEA kayıplı ağ."""
    dc, sc = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(RES / "veri", dc)
    _, _, te = split_indices(len(ds.u), sc)
    pos = {ds.meta[i]["index"]: i for i in te}
    models = {k: load_model(k, ds.passive, sc)[0] for k in ("cnn", "cnn_fizik")}
    fig, axes = plt.subplots(2, 3, figsize=(10, 9.2), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.79, bottom=0.11, wspace=0.05, hspace=0.12)
    header(fig, "Aynı problem, üç yöntem",
           "Her satır, ağın eğitimde hiç görmediği bir test problemi. Tüm tasarımlar aynı kütlede;\n"
           "rijitlik, ikili tasarımın sonlu elemanlar analizinden (FEA) ölçüldü.")
    cols = [("opt", "FEA optimizasyonu", "~1 dakika"), ("cnn", "Sinir ağı, klasik eğitim", "5 ms"),
            ("cnn_fizik", "Sinir ağı, FEA kayıplı eğitim", "5 ms")]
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
        for c_i, (k, title, t) in enumerate(cols):
            c, _, rb = fea_check(ev, M, *fields[k])
            ax = axes[r_i, c_i]
            draw_design(ax, ev, rb, fields[k][1], mat)
            ratio = c / row["c_ref"]
            out.append([mat.upper(), k, round(row["phi_deg"], 1), round(row["mass_fraction"], 3), round(c, 3),
                        round(ratio, 3)])
            if r_i == 0:
                ax.set_title(f"{title}\n", color=INK, fontsize=11, fontweight="bold", pad=2)
                ax.text(0.5, 1.02, f"süre: {t}", transform=ax.transAxes, ha="center", va="bottom", color=SUB,
                        fontsize=9.5)
            if k == "opt":
                tag, tc = "referans", SUB
            else:
                tag = f"%{100 * abs(ratio - 1):.1f} daha {'esnek' if ratio > 1 else 'rijit'}"
                tc = "#b3261e" if ratio > 1 else "#1b7f3b"
            ax.text(97, 92, tag, ha="right", va="top", color=tc, fontsize=10.5, fontweight="bold")
            ax.text(97, 84, f"c = {c:.1f} N·mm", ha="right", va="top", color=SUB, fontsize=9)
        y = axes[r_i, 0].get_position()
        fig.text(0.055, y.y0 + 0.5 * y.height, f"{NAME[mat]}\nyük açısı φ = {row['phi_deg']:.0f}°",
                 ha="center", va="center", rotation=90, color=INK, fontsize=10.5, fontweight="bold", linespacing=1.5)
    handles = [Patch(color=LAYERS["cfrp"][k], label=f"{k + 1}") for k in range(4)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.1, 0.055), ncol=4, frameon=False, fontsize=8.5,
               title="renk tonu = yerel katman sayısı", title_fontsize=8.5, handlelength=1.2, columnspacing=0.8,
               alignment="left", labelcolor=SUB)
    fig.text(0.53, 0.075, "çizgiler = fiber yönü  ·  kalın siyah kenar = ankastre\nc = esneklik (compliance), "
             "düşük = daha rijit", ha="left", va="center", fontsize=8.5, color=SUB, linespacing=1.5)
    footer(fig)
    save(fig, "ml_tasarimlar.png")
    return out


def test_plot(rows):
    methods = [("c_knn", "En yakın örneği\nkopyala", "öğrenme yok"), ("c_cnn", "Sinir ağı,\nklasik eğitim", "MSE kaybı"),
               ("c_cnn_fizik", "Sinir ağı,\nFEA kayıplı eğitim", "kayıpta FEA")]
    fig = plt.figure(figsize=(10, 7.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.19, 0.86, 0.6])
    header(fig, "FEA'yı kayba koyunca ağ, optimizasyondan daha iyi tasarladı",
           "100 görülmemiş problemde her tasarımın esnekliği, o problemin FEA optimumuna oranla.\n"
           "1'in altı: optimizasyonun bulduğundan daha rijit tasarım.")
    g = np.random.default_rng(0)
    out = []
    for j, (key, _, _) in enumerate(methods):
        for s, mat in ((-0.18, "cfrp"), (0.18, "gfrp")):
            q = np.array([r[key] / r["c_ref"] for r in rows if r["material"] == mat])
            ax.scatter(j + s + g.uniform(-0.07, 0.07, len(q)), np.minimum(q, 1.6), s=18, color=COL[mat], alpha=0.7,
                       edgecolors="white", linewidths=0.4, zorder=3)
            m = float(np.median(q))
            ax.plot([j + s - 0.14, j + s + 0.14], [m, m], color=INK, lw=2.4, zorder=4, solid_capstyle="round")
            ax.text(j + s, 0.862, f"{m:.3f}", ha="center", va="center", fontsize=9.5, color=INK, fontweight="bold")
            out.append([key, mat.upper(), round(m, 4), int((q > 1.6).sum())])
    ax.axhline(1.0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(2.88, 1.004, "FEA optimumu = 1", ha="right", va="bottom", color=MUTED, fontsize=8.5)  # boş sağ kenar
    ax.axhline(0.885, color=GRID, lw=0.8)
    ax.text(-0.58, 0.862, "medyan", ha="left", va="center", fontsize=8.5, color=MUTED, style="italic")
    ax.annotate("yük yolu kopuk tasarımlar\n(4.5 kata kadar esnek)", xy=(1.18, 1.6), xytext=(1.62, 1.5),
                fontsize=9, color=SUB, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, connectionstyle="arc3,rad=0.2"))
    ax.annotate("örneklerin %79'unda\noptimizasyondan daha rijit", xy=(2.18, 0.955), xytext=(2.5, 1.2),
                fontsize=9, color=SUB, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, connectionstyle="arc3,rad=-0.2"))
    ax.set_ylim(0.845, 1.65)
    ax.set_xlim(-0.6, 2.9)
    ax.set_xticks(range(3), [f"{a}\n" for _, a, _ in methods])
    for j, (_, _, b) in enumerate(methods):
        ax.text(j, -0.13, b, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=MUTED,
                style="italic")
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=0, pad=8)
    ax.set_yticks([0.9, 1.0, 1.2, 1.4, 1.6], ["0.9", "1.0", "1.2", "1.4", "≥ 1.6"])
    ax.set_ylim(0.845, 1.65)
    ax.set_ylabel("esneklik / FEA optimumu")
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], color=COL["cfrp"], ls="", marker="o", ms=7, label=NAME["cfrp"]),
                       Line2D([], [], color=COL["gfrp"], ls="", marker="o", ms=7, label=NAME["gfrp"]),
                       Line2D([], [], color=INK, lw=2.4, label="medyan")],
              loc="upper left", frameon=False, fontsize=9, labelcolor=SUB)
    footer(fig, "Not: 'optimizasyondan daha iyi' = veri setini üreten 300 adımlık yerel optimizasyondan; global optimum "
                "iddiası değil. 200×200 mesh'te yeniden analizde sonuç değişmedi.")
    save(fig, "ml_test.png")
    return out


def sweep_plot(rows):
    with open(ML / "tarama.csv", encoding="utf-8") as f:
        sw = [{k: (v if k == "material" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    fig = plt.figure(figsize=(10, 7.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.17, 0.58, 0.62])
    header(fig, "Aynı kütlede cam elyaf braket ≈ 4.8 kat daha esnek",
           "Eğitilmiş ağın 25 yük açısı için ürettiği tasarımlar, her biri FEA ile analiz edildi (kütle oranı 0.225).\n"
           "Halkalar: benzer kütleli test problemlerinin FEA optimumları.")
    out = []
    for mat in ("cfrp", "gfrp"):
        s = [x for x in sw if x["material"] == mat]
        ax.plot([x["phi_deg"] for x in s], [x["c_cnn"] for x in s], color=COL[mat], lw=2.6, zorder=3)
        t = [x for x in rows if x["material"] == mat and abs(x["mass_fraction"] - 0.225) < 0.02]
        ax.scatter([x["phi_deg"] for x in t], [x["c_ref"] for x in t], s=36, facecolors="white", edgecolors=COL[mat],
                   linewidths=1.5, zorder=4)
        out += [[mat.upper(), x["phi_deg"], round(x["c_cnn"], 3)] for x in s]
        # etiketler eğrilerin yanındaki boş alanda: GFRP eğrinin üstünde (φ = 30°), CFRP eğrinin altında (φ = −20°)
        x_l, y_l, va = (30, 235, "bottom") if mat == "gfrp" else (-22, 33, "top")
        ax.text(x_l, y_l, NAME[mat], color=COL[mat], fontsize=10.5, fontweight="bold", va=va, ha="left")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlim(-63, 63)
    ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}°"))
    ax.set_xlabel("yük açısı φ   (0° = aşağı, + = dışa doğru)")
    ax.set_ylabel("esneklik c [N·mm]   (düşük = rijit, log ölçek)")
    ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    c0 = {m: next(x["c_cnn"] for x in sw if x["material"] == m and x["phi_deg"] == 0) for m in ("cfrp", "gfrp")}
    ax.annotate("", xy=(0, c0["cfrp"] * 1.04), xytext=(0, c0["gfrp"] / 1.04),
                arrowprops=dict(arrowstyle="<->", color=SUB, lw=1.1))
    ax.text(2.5, np.sqrt(c0["cfrp"] * c0["gfrp"]), f"×{c0['gfrp'] / c0['cfrp']:.1f}", color=INK, fontsize=12,
            fontweight="bold", va="center")
    # Sağ panel: basit sınırlar
    fig.text(0.725, 0.76, "Bu oran fiziksel olarak\nbeklenen aralıkta mı?", fontsize=11, fontweight="bold",
             color=INK, va="top", linespacing=1.35)
    fig.text(0.725, 0.665,
             "Aynı kütlede cam elyaf, yoğunluğu\nyüksek olduğu için 1.13 kat ince.\n\n"
             "Tüm yük fiber yönünde\ntaşınsaydı:\n   (E₁ oranı 4.69) × 1.13 = 5.31\n\n"
             "Laminat yönsüz (quasi-\nizotropik) olsaydı:\n   (E_QI oranı 3.67) × 1.13 = 4.16\n\n"
             "Ağın tasarımları: 4.42 – 4.91\n→ iki sınırın arasında: yük\nbüyük ölçüde fiber yönünde\ntaşınıyor.",
             fontsize=9.3, color=SUB, va="top", linespacing=1.4)
    footer(fig, "Malzemeler: T300/5208 karbon/epoksi ve E-cam/epoksi (Kaw, Mechanics of Composite Materials, Tablo 2.1).")
    save(fig, "ml_cfrp_gfrp.png")
    return out


def angle_cost(rows):
    """Klasik eğitimli ağın hata ayrıştırması: yalnız açı hatası (gerçek topoloji + tahmini açılar) ve yalnız topoloji."""
    fig = plt.figure(figsize=(10, 7.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.1, 0.17, 0.86, 0.58])
    header(fig, "Aynı fiber açısı hatası, karbon fiberde 8 kat daha pahalı",
           "Klasik eğitimli ağın ortalama ~10° açı hatası, optimum topolojiye uygulandığında rijitlikten ne götürüyor?\n"
           "Karbon fiber çok daha anizotrop: E₁/E₂ = 17.6 (cam elyafta 4.7).")
    parts = [("c_cnn_teta", "yalnız fiber açısı hatası\n(doğru şekil, tahmini açılar)"),
             ("c_cnn_rho", "yalnız şekil hatası\n(tahmini şekil, doğru açılar)")]
    w, out = 0.34, []
    for s, mat in ((-w / 2 - 0.01, "cfrp"), (w / 2 + 0.01, "gfrp")):
        vals = [100 * (med(rows, k, mat) - 1) for k, _ in parts]
        b = ax.bar(np.arange(len(parts)) + s, vals, w, color=COL[mat], label=NAME[mat], zorder=3)
        ax.bar_label(b, labels=[f"%{v:.1f}" for v in vals], fontsize=11, color=INK, padding=3, fontweight="bold")
        out += [[mat.upper(), k, round(v, 2)] for (k, _), v in zip(parts, vals)]
    ax.set_xticks(range(len(parts)), [p[1] for p in parts])
    ax.tick_params(axis="x", labelsize=10, colors=INK, length=0, pad=8)
    ax.set_ylabel("rijitlik kaybı, medyan [%]")
    ax.set_ylim(0, 30)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=SUB)
    footer(fig, "Ayrıştırma: ağın tahmini, FEA optimumunun ya yalnız fiber açılarıyla ya da yalnız şekliyle değiştirilip "
                "aynı kütlede yeniden analiz edildi.")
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
