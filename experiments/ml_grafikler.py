r"""Veri güdümlü model grafikleri ve φ taraması → experiments/results/ml/

Önce ml_egit.py (mlp, cnn) ve ml_degerlendir.py çalışmış olmalı.
Tarama: fizik ince ayarlı CNN (yoksa MSE CNN) ile φ ∈ [−60°, 60°], kütle oranı 0.225 (aralığın ortası), iki malzeme. Her nokta için
tahmin edilen tasarım SAF FEA ile analiz edilir (tarama.csv). Bu noktalar için FEA optimumu YOKTUR;
yalnızca modelin ürettiği tasarımların gerçek c'sidir.
Çalıştır: .venv\Scripts\python experiments\ml_grafikler.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import DTYPE, DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.optimize import DesignEvaluator, target_mass  # noqa: E402
from cfao.config import direct_config  # noqa: E402
from cfao.mesh import make_lbracket  # noqa: E402
from cfao.surrogate import K, encode, fea_check, load_dataset, split_indices, to_elements, unit_cs  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "ml"
MAT_COLOR = {"cfrp": "#2a78d6", "gfrp": "#eb6834"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
MASS_SWEEP = 0.225
LABEL = {"cnn": "CNN (MSE)", "mlp": "MLP (MSE)", "cnn_fizik": "CNN (fizik ayarlı)", "mlp_fizik": "MLP (fizik ayarlı)"}


def read_rows():
    with open(OUT / "test_sonuclari.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "material":
                r[k] = float(v)
    return rows


def learning_curves():
    fz = OUT / "cnn_fizik_gecmis.json"
    fig, axs = plt.subplots(1, 2 if fz.exists() else 1, figsize=(10.4 if fz.exists() else 5.2, 3.2), squeeze=False)
    ax = axs[0, 0]
    for kind, ls in (("mlp", "--"), ("cnn", "-")):
        h = json.loads((OUT / f"{kind}_gecmis.json").read_text(encoding="utf-8"))
        ax.plot(h["egitim"], ls, color=MUTED, lw=1.2)
        ax.plot(h["dogrulama"], ls, color=INK, lw=2, label=f"{kind.upper()} ({h['parametre_sayisi'] / 1e6:.1f} M parametre)")
        ax.plot(h["en_iyi_epoch"], h["dogrulama"][h["en_iyi_epoch"]], "o", ms=8, mfc="white", mec=INK)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("kayıp")
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("Öğrenme eğrileri (koyu: doğrulama, gri: eğitim, ○: seçilen epoch)", color=INK)
    ax.legend(frameon=False)
    if fz.exists():
        h = json.loads(fz.read_text(encoding="utf-8"))
        a = axs[0, 1]
        a.plot(range(len(h["dogrulama_medyan"])), h["dogrulama_medyan"], "-o", color=INK, lw=2, ms=4,
               label="doğrulama: ikili tasarım, saf FEA")
        a.plot(range(1, len(h["fizik"]) + 1), h["fizik"], "--", color=MUTED, lw=1.2, label="eğitim: gri tasarım, c_p=3")
        a.axhline(1, color=MUTED, lw=0.8, ls=":")
        a.set_xlabel("ince ayar epoch'u (0 = MSE modeli)")
        a.set_ylabel("medyan c / c_optimum")
        a.grid(color=GRID, lw=0.6)
        a.set_title("CNN fizik kayıplı ince ayar", color=INK)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "ogrenme_egrileri.png", dpi=200)
    plt.close(fig)


def ratio_strip(rows):
    methods = [("c_knn", "en yakın\nkomşu"), ("c_mlp", "MLP\n(MSE)"), ("c_cnn", "CNN\n(MSE)")]
    if "c_cnn_fizik" in rows[0]:
        methods.append(("c_cnn_fizik", "CNN\n(fizik ayarlı)"))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    g = np.random.default_rng(0)
    for j, (key, _) in enumerate(methods):
        for s, mat in ((-0.17, "cfrp"), (0.17, "gfrp")):
            q = np.array([r[key] / r["c_ref"] for r in rows if r["material"] == mat])
            x = j + s + g.uniform(-0.06, 0.06, len(q))
            ax.scatter(x, q, s=14, color=MAT_COLOR[mat], alpha=0.75, edgecolors="white", linewidths=0.5,
                       label=mat.upper() if j == 0 else None)
            med = np.median(q)
            ax.plot([j + s - 0.12, j + s + 0.12], [med, med], color=INK, lw=2)
            ax.text(j + s, med, f"{med:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axhline(1, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(methods)), [m[1] for m in methods])
    ax.set_ylabel("c / c_optimum  (1 = FEA optimumu kadar rijit)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"Test kümesi ({len(rows)} görülmemiş örnek), saf FEA; çizgi = medyan", color=INK)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "test_oranlari.png", dpi=200)
    plt.close(fig)


def decomposition(rows, m):
    parts = [(f"c_{m}_rho", "yalnız topoloji\n(tahmini ρ, gerçek θ)"), (f"c_{m}_teta", "yalnız açı\n(gerçek ρ, tahmini θ)"),
             (f"c_{m}", "ikisi birlikte\n(model tasarımı)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.36
    for s, mat in ((-w / 2, "cfrp"), (w / 2, "gfrp")):
        vals = [100 * (np.median([r[k] / r["c_ref"] for r in rows if r["material"] == mat]) - 1) for k, _ in parts]
        b = ax.bar(np.arange(3) + s, vals, w - 0.03, color=MAT_COLOR[mat], label=mat.upper())
        ax.bar_label(b, fmt="%.1f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(range(3), [p[1] for p in parts])
    ax.set_ylabel("medyan rijitlik kaybı [%]")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(f"{LABEL[m]} hatasının kaynağı (test kümesi, saf FEA)", color=INK)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"hata_ayrisimi_{m}.png", dpi=200)
    plt.close(fig)


def draw(ax, ev, rho_b, cs, title):
    mesh = ev.problem.mesh
    r = rho_b.numpy()
    ext = (0, mesh.width, 0, mesh.height)
    ax.imshow(r.sum(1).reshape(mesh.nely, mesh.nelx), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=K)
    ang = unit_cs(cs)
    th = 0.5 * torch.atan2(ang["s"][:, 0], ang["c"][:, 0]).numpy()
    xc = mesh.elem_centers
    ex, ey = xc[:, 0] / mesh.dx, xc[:, 1] / mesh.dy
    m = (np.floor(ex) % 2 == 0) & (np.floor(ey) % 2 == 0) & (r[:, 0] > 0.5)
    d = np.stack([np.cos(th[m]), np.sin(th[m])], 1) * 0.9 * mesh.dx
    ax.add_collection(LineCollection(np.stack([xc[m] - d, xc[m] + d], 1), colors="#0d366b", linewidths=0.6))
    ax.set_title(title, color=INK, fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(False)


def examples(rows, ds, te, model, dc, m):
    """Her malzemede CNN oranı medyana en yakın ve en kötü test örneği: üst satır FEA optimumu, alt satır CNN."""
    from cfao.surrogate import sample_evaluator
    pick = []
    for mat in ("cfrp", "gfrp"):
        r = [x for x in rows if x["material"] == mat]
        q = np.array([x[f"c_{m}"] / x["c_ref"] for x in r])
        pick += [(r[int(np.argmin(np.abs(q - np.median(q))))], "medyan"), (r[int(np.argmax(q))], "en kötü")]
    pos = {ds.meta[i]["index"]: i for i in te}
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.2))
    for j, (row, tag) in enumerate(pick):
        i = pos[int(row["index"])]
        ev, M = sample_evaluator(dc, int(row["index"]))
        rt, ct = to_elements(ds.rho[i]), to_elements(ds.cs[i])
        with torch.no_grad():
            rp, cp, _ = model(ds.u[i:i + 1])
        rp, cp = to_elements(rp[0]), to_elements(cp[0])
        _, _, bt = fea_check(ev, M, rt, ct)
        _, _, bp = fea_check(ev, M, rp, cp)
        head = f"{row['material'].upper()}, φ = {row['phi_deg']:.0f}°, m = {row['mass_fraction']:.2f} ({tag})"
        draw(axes[0, j], ev, bt, ct, f"{head}\nFEA optimumu: c = {row['c_ref']:.3g} N·mm")
        draw(axes[1, j], ev, bp, cp, f"{LABEL[m]}:\nc = {row[f'c_{m}']:.3g} N·mm "
                                    f"(×{row[f'c_{m}'] / row['c_ref']:.3f})")
    fig.suptitle("Görülmemiş test örnekleri: gri ton = yerel katman sayısı (0–4), çizgiler = 1. katman fiber yönü",
                 color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"test_ornekleri_{m}.png", dpi=200)
    plt.close(fig)


def sweep(model, dc):
    """CNN ile φ taraması (kütle oranı sabit) → her tasarım saf FEA; ayrıca aynı topoloji + QI laminat."""
    out = []
    for mat in ("cfrp", "gfrp"):
        for phi in np.linspace(-60, 60, 25):
            cfg = direct_config(mat, radius=dc.filter_radius)
            cfg.geometry.nelx = cfg.geometry.nely = dc.nel
            cfg.geometry.n_load_nodes = dc.n_load_nodes
            cfg.geometry.load_angle_deg = float(phi)
            cfg.optim.mass_fraction = MASS_SWEEP
            prob = make_lbracket(cfg.geometry)
            ev = DesignEvaluator(prob, cfg.material, cfg.laminate, "continuous")
            ev_qi = DesignEvaluator(prob, cfg.material, cfg.laminate, "qi")
            M = target_mass(ev, cfg.optim)
            u = torch.tensor([encode(float(phi), MASS_SWEEP, mat, dc)], dtype=DTYPE)
            with torch.no_grad():
                rp, cp, lc = model(u)
            rp, cp = to_elements(rp[0]), to_elements(cp[0])
            c, m, rb = fea_check(ev, M, rp, cp)
            with torch.no_grad():
                c_qi = ev_qi.compliance(rb, {}, 1.0)[0].item()
            out.append({"material": mat, "phi_deg": float(phi), "c_cnn": c, "c_cnn_qi_ayni_topoloji": c_qi,
                        "c_logc_basi": float(np.exp(lc.item())), "M_orani": m})
    with open(OUT / "tarama.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


def comparison(rows, sw):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    ax = axes[0]
    for mat in ("cfrp", "gfrp"):
        s = [x for x in sw if x["material"] == mat]
        ax.plot([x["phi_deg"] for x in s], [x["c_cnn"] for x in s], "-", color=MAT_COLOR[mat], lw=2,
                label=f"{mat.upper()}: model tasarımı (FEA)")
        t = [x for x in rows if x["material"] == mat and abs(x["mass_fraction"] - MASS_SWEEP) < 0.02]
        ax.scatter([x["phi_deg"] for x in t], [x["c_ref"] for x in t], s=22, facecolors="white",
                   edgecolors=MAT_COLOR[mat], linewidths=1.3)
    ax.set_yscale("log")
    ax.set_xlabel("yük açısı φ [°]")
    ax.set_ylabel("compliance c [N·mm]")
    ax.set_title(f"m = {MASS_SWEEP}; ○ test optimumları (|Δm| < 0.02)", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    sc = {m: np.array([x["c_cnn"] for x in sw if x["material"] == m]) for m in ("cfrp", "gfrp")}
    phis = [x["phi_deg"] for x in sw if x["material"] == "cfrp"]
    ax.plot(phis, sc["gfrp"] / sc["cfrp"], color=INK, lw=2)
    ax.set_xlabel("yük açısı φ [°]")
    ax.set_ylabel("c_GFRP / c_CFRP")
    ax.set_title("Aynı kütlede GFRP kaç kat esnek? (model, FEA)", color=INK)
    ax = axes[2]
    for mat in ("cfrp", "gfrp"):
        t = [x for x in rows if x["material"] == mat]
        ax.scatter([x["phi_deg"] for x in t], [x["c_qi"] / x["c_ref"] for x in t], s=14, color=MAT_COLOR[mat],
                   alpha=0.7, edgecolors="white", linewidths=0.5, label=f"{mat.upper()}: QI / optimum (test)")
        s = [x for x in sw if x["material"] == mat]
        ax.plot([x["phi_deg"] for x in s], [x["c_cnn_qi_ayni_topoloji"] / x["c_cnn"] for x in s], "-",
                color=MAT_COLOR[mat], lw=1.5, label=f"{mat.upper()}: QI / model (tarama)")
    ax.set_xlabel("yük açısı φ [°]")
    ax.set_ylabel("c_QI / c_açı-optimize")
    ax.set_title("Fiber yönü kazancı (aynı topoloji)", color=INK)
    ax.legend(frameon=False, fontsize=7.5)
    for a in axes:
        a.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "cfrp_gfrp.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    dc, cfg = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(ROOT / "veri", dc)
    _, _, te = split_indices(len(ds.u), cfg)
    rows = read_rows()
    best = "cnn_fizik" if "c_cnn_fizik" in rows[0] else "cnn"
    learning_curves()
    ratio_strip(rows)
    for m in ("cnn", best):
        decomposition(rows, m)
        examples(rows, ds, te, load_model(m, ds.passive, cfg)[0], dc, m)
    sw = sweep(load_model(best, ds.passive, cfg)[0], dc)
    comparison(rows, sw)
    print("grafikler yazıldı:", OUT)
