r"""Paylaşım görselleri (koyu tema): kendi FEA verisiyle makine öğrenmesi çalışması (docs/ML_RAPOR.md).

Her görsel metinsiz (*.png) ve eksen etiketli (*_eksenli.png); değerler *_degerleri.csv.
Girdi: results/ml/ (ml_degerlendir.py, ml_grafikler.py çıktıları) ve model ağırlıkları.
Çalıştır: .venv\Scripts\python experiments\linkedin_ml.py
"""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import fea_check, load_dataset, sample_evaluator, split_indices, to_elements, unit_cs  # noqa: E402
from linkedin_metinsiz import OUT, TEXT, THEME, TICK, draw_design, legend  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

ML = Path(__file__).resolve().parent / "results" / "ml"
REF = "#8b949e"
GRID = "#262c33"
METHODS = [("c_knn", "en yakın\ntasarımı kopyala"), ("c_cnn", "ağ\n(klasik eğitim)"), ("c_cnn_fizik", "ağ\n(FEA kayıplı eğitim)")]


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=THEME["bg"])
    plt.close(fig)


def write_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_rows():
    with open(ML / "test_sonuclari.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{k: (v if k == "material" else float(v)) for k, v in r.items()} for r in rows]


def style(ax):
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(THEME["edge"])
    ax.tick_params(**TICK)


def designs(rows, labeled):
    """Her malzemede fizik ayarlı ağın oranı medyana en yakın test örneği: optimum | klasik ağ | FEA kayıplı ağ."""
    dc, sc = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(Path(__file__).resolve().parent / "results" / "veri", dc)
    _, _, te = split_indices(len(ds.u), sc)
    pos = {ds.meta[i]["index"]: i for i in te}
    models = {k: load_model(k, ds.passive, sc)[0] for k in ("cnn", "cnn_fizik")}
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4) if labeled else (9, 6), dpi=200, facecolor=THEME["bg"])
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
        for c_i, (k, title) in enumerate((("opt", "FEA optimizasyonu\n(~1 dakika)"), ("cnn", "ağ, klasik eğitim\n(5 ms)"),
                                          ("cnn_fizik", "ağ, FEA kayıplı eğitim\n(5 ms)"))):
            c, _, rb = fea_check(ev, M, *fields[k])
            run = SimpleNamespace(ev=ev, rho=rb, ang=unit_cs(fields[k][1]))
            ax = axes[r_i, c_i]
            ax.set_facecolor("none")
            draw_design(ax, run, mat, stride=2)
            ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ratio = c / row["c_ref"] if k != "opt" else 1.0
            out.append([mat.upper(), k, round(row["phi_deg"], 1), round(row["mass_fraction"], 3), round(c, 3),
                        round(ratio, 3)])
            if labeled:
                if r_i == 0:
                    ax.set_title(title, color=TEXT["color"], fontsize=10)
                if k == "opt":
                    txt = "referans"
                else:
                    txt = f"%{100 * abs(ratio - 1):.1f} daha {'esnek' if ratio > 1 else 'rijit'}"
                ax.text(97, 97, txt, ha="right", va="top", color=TEXT["color"], fontsize=9)
                if c_i == 0:  # sağ üst 60×60 mm pasif (boş) bölge
                    ax.text(97, 45, f"{mat.upper()}\nφ = {row['phi_deg']:.0f}°", ha="right", va="bottom",
                            color=THEME["bar"][mat], fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9 if labeled else 0.98, bottom=0.02, wspace=0.04, hspace=0.06)
    save(fig, "ml_tasarimlar" + ("_eksenli" if labeled else "") + ".png")
    return out


def test_plot(rows, labeled):
    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    ax = fig.add_axes([0.13, 0.17, 0.83, 0.76] if labeled else [0.06, 0.08, 0.88, 0.84])
    g = np.random.default_rng(0)
    out = []
    for j, (key, _) in enumerate(METHODS):
        for s, mat in ((-0.17, "cfrp"), (0.17, "gfrp")):
            q = np.array([r[key] / r["c_ref"] for r in rows if r["material"] == mat])
            q_plot = np.minimum(q, 1.6)
            ax.scatter(j + s + g.uniform(-0.07, 0.07, len(q)), q_plot, s=16, color=THEME["bar"][mat], alpha=0.8,
                       edgecolors="none", zorder=3)
            med = float(np.median(q))
            ax.plot([j + s - 0.13, j + s + 0.13], [med, med], color="#f0f3f6", lw=2.2, zorder=4)
            out.append([key, mat.upper(), round(med, 4), int((q > 1.6).sum())])
    ax.axhline(1.0, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_ylim(0.85, 1.65)
    ax.set_xlim(-0.6, len(METHODS) - 0.4)
    style(ax)
    if labeled:
        ax.set_xticks(range(len(METHODS)), [m[1] for m in METHODS])
        ax.tick_params(axis="x", labelsize=9, colors=TEXT["color"], length=0)
        ax.set_yticks([0.9, 1.0, 1.2, 1.4, 1.6], ["0.9", "1.0", "1.2", "1.4", "≥ 1.6"])
        ax.set_ylabel("esneklik / FEA optimumu  (1 = aynı, düşük = daha rijit)", **TEXT)
        ax.text(0.5, 0.995, "FEA optimumu", ha="center", va="top", color=REF, fontsize=8)  # gruplar arası boşluk
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        legend(ax, [Line2D([], [], color=THEME["bar"]["cfrp"], ls="", marker="o", ms=6, label="CFRP"),
                    Line2D([], [], color=THEME["bar"]["gfrp"], ls="", marker="o", ms=6, label="GFRP"),
                    Line2D([], [], color="#f0f3f6", lw=2.2, label="medyan")], loc="upper right")
    else:
        ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ml_test" + ("_eksenli" if labeled else "") + ".png")
    return out


def sweep_plot(rows, labeled):
    with open(ML / "tarama.csv", encoding="utf-8") as f:
        sw = [{k: (v if k == "material" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    ax = fig.add_axes([0.13, 0.13, 0.83, 0.80] if labeled else [0.06, 0.08, 0.88, 0.84])
    out = []
    for mat in ("cfrp", "gfrp"):
        s = [x for x in sw if x["material"] == mat]
        ax.plot([x["phi_deg"] for x in s], [x["c_cnn"] for x in s], color=THEME["bar"][mat], lw=2.4, zorder=3)
        t = [x for x in rows if x["material"] == mat and abs(x["mass_fraction"] - 0.225) < 0.02]
        ax.scatter([x["phi_deg"] for x in t], [x["c_ref"] for x in t], s=34, facecolors=THEME["bg"],
                   edgecolors=THEME["bar"][mat], linewidths=1.4, zorder=4)
        out += [[mat.upper(), x["phi_deg"], round(x["c_cnn"], 3)] for x in s]
    ax.set_yscale("log")
    ax.set_xlim(-63, 63)
    style(ax)
    ax.minorticks_off()
    if labeled:
        ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
        ax.set_xticks([-60, -30, 0, 30, 60])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}°"))
        ax.set_xlabel("yük açısı φ  (0° = aşağı)", **TEXT)
        ax.set_ylabel("esneklik c [N·mm]  (düşük = daha rijit, log ölçek)", **TEXT)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.annotate("", xy=(0, 40), xytext=(0, 193), arrowprops=dict(arrowstyle="<->", color=REF, lw=1))
        ax.text(3, 88, "aynı kütlede\n≈ 4.8 kat", color=TEXT["color"], fontsize=9, va="center")
        legend(ax, [Line2D([], [], color=THEME["bar"]["cfrp"], lw=2.4, label="CFRP, ağın tasarımı (FEA ile analiz)"),
                    Line2D([], [], color=THEME["bar"]["gfrp"], lw=2.4, label="GFRP, ağın tasarımı (FEA ile analiz)"),
                    Line2D([], [], color=REF, ls="", marker="o", mfc=THEME["bg"], ms=6,
                           label="test problemlerinin FEA optimumları")], loc="lower center")
    else:
        ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ml_cfrp_gfrp" + ("_eksenli" if labeled else "") + ".png")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    for labeled in (False, True):
        d = designs(rows, labeled)
        t = test_plot(rows, labeled)
        s = sweep_plot(rows, labeled)
    write_csv("ml_tasarimlar_degerleri.csv", ["malzeme", "tasarim", "phi_deg", "kutle_orani", "c_Nmm", "c/c_opt"], d)
    write_csv("ml_test_degerleri.csv", ["yontem", "malzeme", "medyan_c/c_opt", "1.6_ustu_ornek"], t)
    write_csv("ml_cfrp_gfrp_degerleri.csv", ["malzeme", "phi_deg", "c_Nmm"], s)
    print("yazıldı:", OUT)
