r"""Paylaşım görselleri (koyu tema), yeni deneyler: genelleme ve NN–klasik karşılaştırması.

Her görsel metinsiz (*.png) ve eksen etiketli (*_eksenli.png) olarak; değerler *_degerleri.csv.
Girdi: results/analiz/karsilastirma.json (analiz_karsilastirma.py) ve seçilen koşullu ağ sürümü (genelleme/).
Çalıştır: .venv\Scripts\python experiments\linkedin_yeni.py
"""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import GeometryConfig, LaminateConfig, MATERIALS
from cfao.mesh import make_lbracket
from cfao.optimize import DesignEvaluator
from kayit import R, Run
from linkedin_metinsiz import OUT, TEXT, THEME, TICK, draw_design, label_design, legend

LIGHT = "#c9d1d9"
REF = "#8b949e"


def bare(ax):
    ax.set_facecolor("none")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(THEME["edge"])


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=THEME["bg"])
    plt.close(fig)


def write_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def generalization(k, labeled):
    rows = k["genelleme"]["satirlar"]
    phi = [r["phi_deg"] for r in rows]
    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    ax = fig.add_axes([0.12, 0.13, 0.84, 0.80] if labeled else [0.06, 0.08, 0.88, 0.84])
    ax.plot(phi, [r["c_bireysel"] for r in rows], color=REF, lw=1.2, marker="o", ms=4, zorder=2)
    tr = [r for r in rows if r["kume"] == "egitim"]
    te = [r for r in rows if r["kume"] == "test"]
    ax.scatter([r["phi_deg"] for r in tr], [r["c_kosullu"] for r in tr], color=THEME["bar"]["cfrp"], s=60, zorder=3)
    ax.scatter([r["phi_deg"] for r in te], [r["c_kosullu"] for r in te], color=THEME["bar"]["gfrp"], marker="*",
               s=220, zorder=4, edgecolor=THEME["bg"], lw=0.6)
    ax.set_ylim(0, max(max(r["c_bireysel"], r["c_kosullu"]) for r in rows) * 1.15)
    ax.set_xlim(min(phi) - 5, max(phi) + 5)
    bare(ax)
    if labeled:
        ax.set_xticks(phi)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}°"))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
        ax.tick_params(**TICK)
        ax.spines["left"].set_visible(True); ax.spines["left"].set_color(THEME["edge"])
        ax.set_xlabel("yük açısı φ  (0° = aşağı)", **TEXT)
        ax.set_ylabel("compliance c [N·mm]  (düşük = daha rijit)", **TEXT)
        legend(ax, [Line2D([], [], color=REF, lw=1.2, marker="o", ms=4, label="her açı için ayrı optimizasyon"),
                    Line2D([], [], color=THEME["bar"]["cfrp"], ls="", marker="o", ms=7, label="tek ağ, eğitim açısı"),
                    Line2D([], [], color=THEME["bar"]["gfrp"], ls="", marker="*", ms=12,
                           label="tek ağ, hiç görmediği açı")], loc="lower left")
    save(fig, "grafik_genelleme" + ("_eksenli" if labeled else "") + ".png")


def unseen_designs(k, labeled):
    G = R / "genelleme"
    sel = k["genelleme"]["secilen_surum"]
    kd = torch.load(G / f"{sel}.pt", weights_only=False)
    cfg = kd["config"]
    lam = LaminateConfig(**{**cfg["laminate"], "discrete_angles_deg": tuple(cfg["laminate"]["discrete_angles_deg"])})
    phis = kd["conditional"]["phi_test_deg"]
    fig = plt.figure(figsize=(12, 4.6 if labeled else 4.2), dpi=200, facecolor=THEME["bg"])
    for i, phi in enumerate(phis):
        geo = replace(GeometryConfig(**cfg["geometry"]), load_angle_deg=phi)
        ev = DesignEvaluator(make_lbracket(geo), MATERIALS[cfg["material_key"]], lam, "continuous")
        d = kd["designs"][phi]
        run = Run(G / f"{sel}.pt", {"rho_sharp": d["rho_sharp"], "ang_sharp": d["ang_sharp"]}, ev, "cfrp",
                  "continuous", 0.0, None, None, None, 1.5)
        ax = fig.add_axes([0.05 + i * 0.32, 0.12 if labeled else 0.04, 0.28, 0.84 if labeled else 0.92])
        draw_design(ax, run, "cfrp")
        f = ev.problem.force.reshape(-1, 2).sum(0) / geo.load_total
        x0, y0 = 100.0, 34.0
        ax.annotate("", xy=(x0 + 16 * f[0], y0 + 16 * f[1]), xytext=(x0, y0), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=THEME["bar"]["gfrp"], lw=2.0, mutation_scale=14))
        ax.set_xlim(-1, 118)
        if labeled:
            label_design(ax, xlabel=True, ylabel=i == 0)
            ax.set_title(f"φ = {phi:g}° (eğitimde görülmedi)", **TEXT)
    fig.savefig(OUT / ("gorulmemis_acilar" + ("_eksenli" if labeled else "") + ".png"), dpi=300,
                facecolor=THEME["bg"])
    plt.close(fig)
    return phis


def nn_vs_classic(k, labeled):
    s = k["nn_ve_dogrudan"]
    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor=THEME["bg"])
    panels = (("c_kutle_esit", "rijitlik (medyan NN = 1)"), ("fiber_puruzluluk_deg", "fiber açısı pürüzlülüğü [°]"))
    for p, (key, ylab) in enumerate(panels):
        ax = fig.add_axes([0.10 + p * 0.47, 0.13, 0.38, 0.78] if labeled else [0.04 + p * 0.50, 0.08, 0.42, 0.84])
        for j, m in enumerate(("cfrp", "gfrp")):
            ref = s[f"nn_{m}"]["c_kutle_esit_medyan"]
            for i, kind in enumerate(("nn", "dogrudan")):
                v = np.array(s[f"{kind}_{m}"][key])
                v = ref / v if key == "c_kutle_esit" else v
                x = j * 2.6 + i
                ax.bar(x, np.median(v), width=0.8, color=THEME["bar"][m], alpha=1.0 if kind == "nn" else 0.45, lw=0)
                ax.scatter([x] * len(v), v, color=LIGHT, s=10, zorder=3, lw=0)
        bare(ax)
        if labeled:
            ax.set_xticks([0, 1, 2.6, 3.6], ["NN", "klasik", "NN", "klasik"])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.tick_params(**TICK)
            ax.tick_params(axis="x", colors=LIGHT, length=0)
            ax.spines["left"].set_visible(True); ax.spines["left"].set_color(THEME["edge"])
            ax.set_ylabel(ylab, **TEXT)
    if labeled:
        fig.legend(handles=[Patch(color=THEME["bar"]["cfrp"], label="CFRP"),
                            Patch(color=THEME["bar"]["gfrp"], label="GFRP")], loc="upper center", ncol=2,
                   frameon=False, fontsize=8.5, labelcolor=TEXT["color"])
    save(fig, "grafik_nn_klasik" + ("_eksenli" if labeled else "") + ".png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    k = json.loads((R / "analiz" / "karsilastirma.json").read_text(encoding="utf-8"))
    with torch.no_grad():
        for lab in (False, True):
            generalization(k, lab)
            unseen_designs(k, lab)
            nn_vs_classic(k, lab)
    g = k["genelleme"]["satirlar"]
    write_csv("grafik_genelleme_degerleri.csv",
              ["phi_deg", "kume", "c_ayri_optimizasyon_Nmm", "c_tek_ag_Nmm", "oran_tek_ag_bolu_ayri",
               "c_en_yakin_egitim_tasarimi_Nmm"],
              [[r["phi_deg"], r["kume"], f"{r['c_bireysel']:.2f}", f"{r['c_kosullu']:.2f}",
                f"{r['kosullu_bolu_bireysel']:.3f}", f"{r['c_komsu_tasarim']:.2f}" if "c_komsu_tasarim" in r else ""]
               for r in g])
    s = k["nn_ve_dogrudan"]
    write_csv("grafik_nn_klasik_degerleri.csv",
              ["malzeme", "yontem", "c_kutle_esit_tohumlar_Nmm", "c_medyan_Nmm", "rijitlik_medyan_NN_1",
               "fiber_puruzluluk_deg_tohumlar", "parametre_sayisi"],
              [[m, kind, " / ".join(f"{v:.2f}" for v in s[f"{kind}_{m}"]["c_kutle_esit"]),
                f"{s[f'{kind}_{m}']['c_kutle_esit_medyan']:.2f}",
                f"{s[f'nn_{m}']['c_kutle_esit_medyan'] / s[f'{kind}_{m}']['c_kutle_esit_medyan']:.3f}",
                " / ".join(f"{v:.2f}" for v in s[f"{kind}_{m}"]["fiber_puruzluluk_deg"]),
                s[f"{kind}_{m}"]["parametre_sayisi"]]
               for m in ("cfrp", "gfrp") for kind in ("nn", "dogrudan")])
    print("yazıldı:", OUT)
