r"""Paylaşım için tek görsel (1600×2000 px, 4:5) → experiments/results/linkedin/cfao_ozet.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analiz import INK, MAT_COLOR, MUTED, draw_design
from kayit import R, load_run

OUT = R / "linkedin"


def best_seed(mat, mode):
    paths = [R / "day4" / f"{mat}_{mode}.pt"] + [R / "day6" / f"{mat}_{mode}_seed{s}.pt" for s in (1, 2)]
    runs = [load_run(p) for p in paths]
    return min(runs, key=lambda r: r.c)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    a = json.loads((R / "analiz" / "analiz.json").read_text(encoding="utf-8"))
    hyp, hiz = a["hipotez_oranlari"], a["hizalanma"]
    with torch.no_grad():
        panels = [(best_seed("cfrp", "fixed0"), "CFRP, fiberler sabit 0°", "#0d366b"),
                  (best_seed("cfrp", "continuous"), "CFRP, fiber yönü optimize", "#0d366b"),
                  (best_seed("gfrp", "continuous"), "GFRP, fiber yönü optimize", "#7a2e0b")]

    fig = plt.figure(figsize=(8, 10), dpi=200, facecolor="white")
    fig.text(0.06, 0.955, "Topoloji + fiber yönü optimizasyonu", fontsize=21, weight="bold", color=INK)
    fig.text(0.06, 0.925, "Kompozit L-braket · aynı kütle · sinir ağı ile parametrize edilmiş tasarım",
             fontsize=11.5, color=MUTED)

    for i, (run, title, col) in enumerate(panels):
        ax = fig.add_axes([0.04 + i * 0.315, 0.56, 0.29, 0.32])
        draw_design(ax, run, stride=3, color=col)
        ax.set_title(f"{title}\nc = {run.c:.0f} N·mm", fontsize=10.5, color=INK)
    fig.text(0.06, 0.545, "Gri ton: yerel katman sayısı (1–4)   ·   çizgiler: fiber yönü   ·   "
             "c: esneklik (küçük = rijit)", fontsize=8.5, color=MUTED)

    def card(x, y, big, small, color):
        fig.text(x, y, big, fontsize=32, weight="bold", color=color)
        fig.text(x, y - 0.012, small, fontsize=10.5, color=INK, va="top", linespacing=1.4)

    c, g = hyp["cfrp_fixed0"], hyp["gfrp_fixed0"]
    card(0.06, 0.47, f"{c['min']:.1f}–{c['max']:.1f}×", "CFRP'de fiber yönü optimizasyonunun\n"
         "sabit 0° laminata göre rijitlik kazancı", MAT_COLOR["cfrp"])
    card(0.54, 0.47, f"{g['min']:.1f}–{g['max']:.1f}×", "GFRP'de aynı kazanç\n(daha az anizotrop malzeme)",
         MAT_COLOR["gfrp"])
    al = max(hiz["cfrp_continuous"]["ort_deg"], hiz["gfrp_continuous"]["ort_deg"])
    card(0.06, 0.33, f"< {np.ceil(al * 10) / 10:.1f}°", "fiberlerin asal gerilme yönünden ortalama sapması:\n"
         "ağa söylenmeden, fiziğin optimalite koşulu", INK)
    card(0.54, 0.33, "50 koşu", "2 malzeme, 4 açı modu, 3 tohum,\nTsai-Wu kırılma kısıtı, σ ablasyonu", INK)

    fig.add_artist(plt.Line2D([0.06, 0.94], [0.215, 0.215], color="#e4e4e0", lw=1))
    fig.text(0.06, 0.185, "Yöntem", fontsize=11, weight="bold", color=INK)
    fig.text(0.06, 0.165, "Kendi sonlu eleman çözücüm (Q4, ortotropik membran) · PyTorch içinde adjoint duyarlılık\n"
             "Fourier özellikli sinir ağı → katman varlığı + fiber açısı alanları (TOuNN yaklaşımı)\n"
             "Tsai-Wu kırılma kısıtı (P-norm) · tüm sonuçlar NN'siz, keskin tasarım üzerinde yeniden analiz",
             fontsize=9, color=INK, va="top", linespacing=1.6)
    fig.text(0.06, 0.06, "Sınırlama: 2B membran modeli; gerilme değerleri mesh'e bağlı (iç köşe tekilliği). "
             "Ayrıntılar raporda.", fontsize=8, color=MUTED)
    fig.savefig(OUT / "cfao_ozet.png", dpi=200, facecolor="white")
    print("yazıldı:", OUT / "cfao_ozet.png")
