"""Gün 1 doğrulama raporu: konsol kiriş mesh yakınsama tablosu ve grafiği."""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.benchmarks import cantilever
from cfao.config import CFRP_T300_5208, GFRP_EGLASS_EPOXY

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
MESHES = (2, 4, 8, 16, 32)

rows = ["malzeme,theta_deg,nely,nelx,delta_fe_mm,delta_eb_mm,delta_timo_mm,hata_timo_%,hata_eb_%"]
fig, ax = plt.subplots(figsize=(6, 4))
for mat, mk in ((CFRP_T300_5208, "o"), (GFRP_EGLASS_EPOXY, "s")):
    for th, ls in ((0.0, "-"), (90.0, "--")):
        errs = []
        for n in MESHES:
            r = cantilever(mat, math.radians(th), n)
            errs.append(abs(r.err_timo))
            rows.append(f"{mat.name},{th:.0f},{n},{r.nelx},{r.delta_fe:.6e},{r.delta_eb:.6e},"
                        f"{r.delta_timo:.6e},{100 * r.err_timo:+.4f},{100 * r.err_eb:+.4f}")
            print(rows[-1])
        h = 5.0 / np.array(MESHES)
        ax.loglog(h, errs, ls, marker=mk, label=f"{mat.name}, θ={th:.0f}°")
h = 5.0 / np.array(MESHES)
ax.loglog(h, 0.5 * (h / h[0]) ** 2 * 0.1, "k:", label="h² referans")
ax.set_xlabel("eleman boyutu h (mm)")
ax.set_ylabel("|δ_FE / δ_Timoshenko − 1|")
ax.set_title("Konsol kiriş L/H = 20, uç yer değiştirmesi yakınsaması")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "day1_cantilever_convergence.png", dpi=150)
(OUT / "day1_cantilever.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"\nKaydedildi: {OUT}")
