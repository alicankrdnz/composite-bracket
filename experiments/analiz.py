r"""Son analiz: ML bileşeninin değerlendirilmesi, topoloji ve tüm karşılaştırmalar.
Çıktı: experiments/results/analiz/  (şekiller + analiz.json)
"""
import json
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import MATERIALS
from cfao.postprocess import alignment_field
from kayit import CORNER, R, load_run

OUT = R / "analiz"
MAT_COLOR = {"cfrp": "#2a78d6", "gfrp": "#eb6834"}
MAT_NAME = {"cfrp": "CFRP (T300/5208)", "gfrp": "GFRP (E-cam/epoksi)"}
INK, MUTED, GRID, OK_GREEN = "#222222", "#6b6b6b", "#e4e4e0", "#1baf7a"
MODES = ("continuous", "discrete", "qi", "fixed0")
MODE_TR = {"continuous": "sürekli θ", "discrete": "ayrık θ (DMO)", "fixed0": "sabit 0°", "qi": "quasi-izotropik"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 10, "axes.titlecolor": INK})


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def summary_c():
    """Dosya yolu → özet dosyasındaki keskin c (yeniden analizi kontrol etmek için)."""
    out = {}
    for r in json.loads((R / "day4/ozet.json").read_text(encoding="utf-8")):
        out[R / "day4" / f"{r['malzeme']}_{r['mod']}.pt"] = r["c_keskin"]
    for r in json.loads((R / "day6/tohumlar.json").read_text(encoding="utf-8")):
        out[R / "day6" / f"{r['malzeme']}_{r['mod']}_seed{r['seed']}.pt"] = r["c_keskin"]
    for r in json.loads((R / "day6/ozet.json").read_text(encoding="utf-8")):
        out[R / "day6" / f"{r['malzeme']}_{r['mod']}_tsaiwu.pt"] = r["c_keskin"]
    for m in ("cfrp", "gfrp"):
        for r in json.loads((R / f"day7_dondurulmus/{m}.json").read_text(encoding="utf-8")):
            out[R / "day7_dondurulmus" / f"{m}_asama{r['asama']}.pt"] = r["c_keskin"]
    for f in (R / "analiz_sigma").glob("*.json"):
        out[f.with_suffix(".pt")] = json.loads(f.read_text(encoding="utf-8"))["c_keskin"]
    return out


def load_all():
    ref = summary_c()
    runs = {}
    for mat, mode in product(("cfrp", "gfrp"), MODES):
        seeds = (0,) if mode == "qi" else (0, 1, 2)
        for s in seeds:
            runs[("co", mat, mode, s)] = R / "day4" / f"{mat}_{mode}.pt" if s == 0 else \
                R / "day6" / f"{mat}_{mode}_seed{s}.pt"
        runs[("tw", mat, "continuous", 0)] = R / "day6" / f"{mat}_continuous_tsaiwu.pt"
        runs[("tw1", mat, "discrete", 0)] = R / "day6" / f"{mat}_discrete_tsaiwu.pt"
        runs[("tw2", mat, "discrete", 0)] = R / "day7_dondurulmus" / f"{mat}_asama2.pt"
    out = {}
    for k, p in runs.items():
        run = load_run(p)
        assert abs(run.c - ref[p]) <= 1e-8 * ref[p], (p, run.c, ref[p])
        out[k] = run
    return out


def interface_length(solid, active, dx, dy):
    """İç katı–boşluk arayüz uzunluğu [mm]: yalnız İKİ komşusu da aktif olan kenarlar sayılır.
    Pasif kesik bölgeye ya da dış sınıra değen katı kenar arayüz değildir (orası tasarım alanının sınırı)."""
    h = (solid[:, 1:] != solid[:, :-1]) & active[:, 1:] & active[:, :-1]
    v = (solid[1:] != solid[:-1]) & active[1:] & active[:-1]
    return h.sum() * dy + v.sum() * dx


def topology_metrics(run):
    mesh, passive = run.ev.problem.mesh, np.asarray(run.ev.problem.passive)
    r = run.rho.numpy()
    solid = (r[:, 0] > 0.5).reshape(mesh.nely, mesh.nelx)
    active = (~passive).reshape(mesh.nely, mesh.nelx)
    void = active & ~solid
    four = ndimage.generate_binary_structure(2, 1)
    lab, n_solid = ndimage.label(solid, four)
    sizes = np.bincount(lab.ravel())[1:] if n_solid else np.array([0])
    island = float(1 - sizes.max() / sizes.sum()) if n_solid else 0.0
    _, n_void = ndimage.label(void, four)
    interface = interface_length(solid, active, mesh.dx, mesh.dy)
    layers = r.sum(1)[solid.ravel()]
    d = np.linalg.norm(mesh.elem_centers - np.asarray(CORNER), axis=1)
    corner = (d < 10.0) & ~passive
    return {"bosluk_orani": float(void.sum() / active.sum()), "kati_parca_sayisi": int(n_solid), "ada_payi": island,
            "bosluk_bolgesi_sayisi": int(n_void), "arayuz_uzunlugu_mm": float(interface),
            "ort_katman": float(layers.mean()),
            "katman_dagilimi": [float((layers == k).mean()) for k in range(1, r.shape[1] + 1)],
            "kose_doluluk": float((r[corner, 0] > 0.5).mean())}


def outline(ax, mesh):
    W, H = mesh.width, mesh.height
    ax.add_patch(Polygon([(0, 0), (W, 0), (W, 40), (40, 40), (40, H), (0, H)], closed=True, fill=False,
                         ec=MUTED, lw=0.5))
    ax.set_xlim(-1, W + 1); ax.set_ylim(-1, H + 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_design(ax, run, stride=3, fibers=True, color="#0d366b"):
    mesh = run.ev.problem.mesh
    r = run.rho.numpy()
    n = r.sum(1).reshape(mesh.nely, mesh.nelx)
    im = ax.imshow(np.ma.masked_equal(n, 0), origin="lower", extent=(0, mesh.width, 0, mesh.height),
                   cmap="Greys", vmin=0, vmax=r.shape[1] + 0.8)
    th = run.ev.layer_theta(run.rho, run.ang)
    if fibers and th is not None:
        th = th.numpy()[:, 0]
        xc = mesh.elem_centers
        ix, iy = np.floor(xc[:, 0] / mesh.dx), np.floor(xc[:, 1] / mesh.dy)
        m = (ix % stride == 1) & (iy % stride == 1) & (r[:, 0] > 0.5)
        dd = 0.45 * stride * mesh.dx * np.stack([np.cos(th[m]), np.sin(th[m])], 1)
        ax.add_collection(LineCollection(np.stack([xc[m] - dd, xc[m] + dd], 1), colors=color, lw=0.6))
    outline(ax, mesh)
    return im


CASES = [("co", "continuous", "sürekli θ"), ("co", "discrete", "ayrık θ (DMO)"), ("co", "qi", "quasi-izotropik"),
         ("co", "fixed0", "sabit 0°"), ("tw", "continuous", "sürekli θ + Tsai-Wu"),
         ("tw1", "discrete", "ayrık θ + Tsai-Wu (tek aşama)"), ("tw2", "discrete", "ayrık θ + Tsai-Wu (iki aşama)")]


def fig_comparison(runs, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    y = np.arange(len(CASES))[::-1]
    for yi, (kind, mode, label) in zip(y, CASES):
        for j, mat in enumerate(("cfrp", "gfrp")):
            rs = [v for k, v in runs.items() if k[0] == kind and k[1] == mat and k[2] == mode]
            off = 0.14 if mat == "cfrp" else -0.14
            cs = np.array([r.c for r in rs])
            sfs = np.array([r.sf * r.S_max for r in rs if r.S_max is not None])
            for ax, v in ((a1, cs), (a2, sfs)):
                if len(v) == 0:
                    continue
                if len(v) > 1:
                    ax.plot([v.min(), v.max()], [yi + off] * 2, color=MAT_COLOR[mat], lw=1.5, alpha=0.6)
                ax.scatter(v, np.full_like(v, yi + off), s=22, color=MAT_COLOR[mat], zorder=3,
                           edgecolor="white", lw=0.6, label=MAT_NAME[mat] if (yi == y[0] and ax is a1) else None)
            out.setdefault("karsilastirma", []).append(
                {"durum": label, "malzeme": mat, "c": cs.tolist(), "SF_S": sfs.tolist()})
    a1.set_xscale("log"); a2.set_xscale("log")
    a1.set_yticks(y, [c[2] for c in CASES])
    a1.set_xlabel("compliance c [N·mm]  (küçük = daha rijit, log)")
    a2.set_xlabel("SF·S_max  (Tsai-Wu, SF = 1.5; ≤ 1 → kısıt sağlanır, log)")
    a2.axvspan(1e-2, 1.0, color=OK_GREEN, alpha=0.08, lw=0)
    a2.axvline(1.0, color=OK_GREEN, lw=1.2)
    a2.set_xlim(0.5, 40)
    a2.text(0.95, y[0] + 0.35, "izin verilen" + chr(10) + "bölge", color=OK_GREEN, ha="right", va="center", fontsize=8)
    for ax in (a1, a2):
        clean(ax, "x")
        ax.axhline(y[3] - 0.5, color=MUTED, lw=0.5, ls=":")
    a1.text(a1.get_xlim()[0] * 1.05, y[3] - 0.45, "↑ yalnız compliance   ↓ Tsai-Wu kısıtlı", fontsize=7.5,
            color=MUTED, va="bottom")
    a1.legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Tüm karşılaştırmalar, aynı kütle M*. Nokta = bir koşu (compliance-only modlarda 3 tohum); "
                 "çizgi = tohum aralığı", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "A_tum_karsilastirmalar.png", dpi=200)
    plt.close(fig)


MODE_STYLE = {"continuous": dict(color=INK, ls="-"), "discrete": dict(color=INK, ls="--"),
              "qi": dict(color=MUTED, ls=":"), "fixed0": dict(color=MUTED, ls="-.")}


def fig_convergence(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    rows = []
    for (kind, mat, mode, s), r in runs.items():
        h = r.data["history"]
        c = np.array(h["compliance"])
        tail = abs(c[-1] - c[-51]) / c[-1] if len(c) > 50 else float("nan")
        rows.append({"durum": kind, "malzeme": mat, "mod": mode, "tohum": s, "iterasyon": len(c),
                     "son50_goreli_degisim": float(tail)})
        if kind == "co" and s == 0:
            ax = axes[0] if mat == "cfrp" else axes[1]
            ax.semilogy(c / c[-1], lw=1.0, label=MODE_TR[mode], **MODE_STYLE[mode])
    for ax, mat in zip(axes[:2], ("cfrp", "gfrp")):
        ax.set_title(f"{MAT_NAME[mat]}: c(it) / c(son), tohum 0")
        ax.set_xlabel("iterasyon"); ax.axhline(1, color=MUTED, lw=0.5)
        ax.set_ylim(0.8, 30); clean(ax)
    axes[0].legend(frameon=False, fontsize=7.5)
    for mat in ("cfrp", "gfrp"):
        for kind, ls in (("tw", "-"), ("tw2", "--")):
            r = runs[(kind, mat, "continuous" if kind == "tw" else "discrete", 0)]
            g = r.data["history"]["extra"]["G_TW"]
            lab = f"{mat.upper()} {'sürekli' if kind == 'tw' else 'ayrık, 2. aşama'}"
            axes[2].semilogy(g, ls=ls, color=MAT_COLOR[mat], lw=1.1, label=lab)
    axes[2].axhline(1, color=OK_GREEN, lw=1)
    axes[2].set_title("Tsai-Wu ölçüsü G (gri tasarım, SF dahil)"); axes[2].set_xlabel("iterasyon")
    axes[2].legend(frameon=False, fontsize=7.5); clean(axes[2])
    fig.tight_layout()
    fig.savefig(OUT / "B_yakinsama.png", dpi=200)
    plt.close(fig)
    out["yakinsama"] = rows


def fig_gray_sharp(runs, out):
    rows = []
    for (kind, mat, mode, s), r in runs.items():
        h = r.data["history"]
        rows.append({"durum": kind, "malzeme": mat, "mod": mode, "tohum": s, "c_gri": h["compliance"][-1],
                     "c_keskin": r.c, "fark_yuzde": 100 * (r.c / h["compliance"][-1] - 1),
                     "grilik": h["gray"][-1], "aci_grilik": h["angle_gray"][-1]})
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = [("co", m) for m in MODES] + [("tw", "continuous"), ("tw1", "discrete"), ("tw2", "discrete")]
    names = [MODE_TR[m] for m in MODES] + ["sürekli + TW", "ayrık + TW (1 aşama)", "ayrık + TW (2 aşama)"]
    for i, (kind, mode) in enumerate(labels):
        for mat in ("cfrp", "gfrp"):
            v = [r["fark_yuzde"] for r in rows if r["durum"] == kind and r["mod"] == mode and r["malzeme"] == mat]
            ax.scatter(np.full(len(v), i + (-0.12 if mat == "cfrp" else 0.12)), v, s=20, color=MAT_COLOR[mat],
                       edgecolor="white", lw=0.5, zorder=3, label=MAT_NAME[mat] if i == 0 else None)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(labels)), names, rotation=20, ha="right")
    ax.set_ylabel("c_keskin / c_gri − 1  [%]")
    ax.set_title("NN'nin ürettiği gri tasarım ile eşiklenmiş (raporlanan) tasarımın farkı")
    clean(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "C_gri_keskin_farki.png", dpi=200)
    plt.close(fig)
    out["gri_keskin"] = rows


def fig_seeds_hypothesis(runs, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    res = {}
    for i, mode in enumerate(("continuous", "discrete", "fixed0")):
        for mat in ("cfrp", "gfrp"):
            cs = np.array([runs[("co", mat, mode, s)].c for s in (0, 1, 2)])
            off = -0.12 if mat == "cfrp" else 0.12
            a1.scatter(np.full(3, i + off), cs / cs.min(), s=22, color=MAT_COLOR[mat], edgecolor="white", lw=0.5,
                       zorder=3, label=MAT_NAME[mat] if i == 0 else None)
            res.setdefault("tohum_yayilimi", {})[f"{mat}_{mode}"] = float(cs.max() / cs.min())
    a1.set_xticks(range(3), [MODE_TR[m] for m in ("continuous", "discrete", "fixed0")])
    a1.set_ylabel("c / c(en iyi tohum)"); a1.set_title("Tohum (ağ başlangıcı) yayılımı, 3 tohum")
    clean(a1); a1.legend(frameon=False, fontsize=8)

    refs = ("fixed0", "qi", "discrete")
    for i, ref in enumerate(refs):
        for mat in ("cfrp", "gfrp"):
            cc = [runs[("co", mat, "continuous", s)].c for s in (0, 1, 2)]
            cr = [runs[("co", mat, ref, s)].c for s in ((0,) if ref == "qi" else (0, 1, 2))]
            ratios = np.array([b / a for a in cc for b in cr])
            off = -0.12 if mat == "cfrp" else 0.12
            a2.plot([i + off] * 2, [ratios.min(), ratios.max()], color=MAT_COLOR[mat], lw=2.5, alpha=0.5)
            a2.scatter(i + off, np.median(ratios), s=30, color=MAT_COLOR[mat], edgecolor="white", zorder=3,
                       label=f"{MAT_NAME[mat]}, E1/E2 = {MATERIALS[mat].E1 / MATERIALS[mat].E2:.1f}" if i == 0 else None)
            a2.text(i + off + (-0.05 if mat == "cfrp" else 0.05), np.median(ratios),
                    f"{ratios.min():.1f}–{ratios.max():.1f}", fontsize=7.5, color=INK, va="center",
                    ha="right" if mat == "cfrp" else "left")
            res.setdefault("hipotez_oranlari", {})[f"{mat}_{ref}"] = {
                "min": float(ratios.min()), "medyan": float(np.median(ratios)), "max": float(ratios.max()),
                "en_iyi_en_iyi": float(min(cr) / min(cc))}
    a2.axhline(1, color=MUTED, lw=0.6, ls="--")
    a2.set_ylim(0, 9)
    a2.set_xticks(range(3), ["sabit 0°", "quasi-izotropik", "ayrık θ"])
    a2.set_ylabel("c(referans) / c(sürekli θ)")
    a2.set_title("Fiber yönü optimizasyonunun kazancı\n(nokta: tüm tohum çiftlerinin medyanı, çizgi: min–max)")
    clean(a2); a2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "D_tohum_hipotez.png", dpi=200)
    plt.close(fig)
    out.update(res)


def fig_alignment(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    res = {}
    styles = {"continuous": "-", "discrete": "--", "fixed0": ":"}
    for mat, mode in product(("cfrp", "gfrp"), ("continuous", "discrete", "fixed0")):
        r = runs[("co", mat, mode, 0)]
        d, w = alignment_field(r.ev, r.rho, r.u, r.ang)
        d, w = np.degrees(d.numpy().ravel()), w.numpy().ravel()
        m = w > 0
        order = np.argsort(d[m])
        cdf = np.cumsum(w[m][order]) / w[m].sum()
        axes[0].plot(d[m][order], cdf, ls=styles[mode], color=MAT_COLOR[mat], lw=1.2,
                     label=f"{mat.upper()}, {MODE_TR[mode]}")
        res[f"{mat}_{mode}"] = {"ort_deg": float((w * d).sum() / w.sum()),
                                "enerji_payi_5deg_alti": float(w[m][d[m] < 5].sum() / w[m].sum())}
    axes[0].set_xlabel("|θ − φ_asal|  [°]"); axes[0].set_ylabel("birikimli şekil değiştirme enerjisi payı")
    axes[0].set_title("Fiber yönü – asal gerilme yönü farkı (tohum 0)")
    axes[0].set_xlim(0, 90); clean(axes[0], "both"); axes[0].legend(frameon=False, fontsize=7)
    for ax, mat in zip(axes[1:], ("cfrp", "gfrp")):
        r = runs[("co", mat, "continuous", 0)]
        d, w = alignment_field(r.ev, r.rho, r.u, r.ang)
        mesh = r.ev.problem.mesh
        f = np.ma.masked_where(r.rho.numpy()[:, 0] < 0.5, np.degrees(d.numpy()[:, 0])).reshape(mesh.nely, mesh.nelx)
        im = ax.imshow(f, origin="lower", extent=(0, mesh.width, 0, mesh.height), cmap="Blues_r", vmin=0, vmax=45)
        outline(ax, mesh)
        ax.set_title(f"{mat.upper()} sürekli θ, 1. katman\n|θ − φ| (açık = hizasız)")
    fig.colorbar(im, ax=axes[1:], fraction=0.03).set_label("[°]")
    fig.savefig(OUT / "E_fiber_gerilme_hizalanmasi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    out["hizalanma"] = res


def fig_sigma(runs, out):
    ref = summary_c()
    data = {}
    for f in sorted((R / "analiz_sigma").glob("*.pt")):
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        r = load_run(f)
        assert abs(r.c - ref[f]) <= 1e-8 * ref[f]
        data[(meta["sigma"], meta["seed"])] = r
    for s in (0, 1, 2):
        data[(4.0, s)] = runs[("co", "cfrp", "continuous", s)]
    sigmas = sorted({k[0] for k in data})
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, len(sigmas), height_ratios=[1.15, 1])
    for j, sg in enumerate(sigmas):
        ax = fig.add_subplot(gs[0, j])
        draw_design(ax, data[(sg, 0)], fibers=True)
        ax.set_title(f"σ = {sg:g}" + ("  (varsayılan)" if sg == 4 else "") + f"\nc = {data[(sg, 0)].c:.1f}")
    rows = []
    for (sg, s), r in sorted(data.items()):
        tm = topology_metrics(r)
        h = r.data["history"]
        rows.append({"sigma": sg, "tohum": s, "c": r.c, "gri_keskin_fark_yuzde": 100 * (r.c / h["compliance"][-1] - 1),
                     "arayuz_uzunlugu_mm": tm["arayuz_uzunlugu_mm"], "kati_parca_sayisi": tm["kati_parca_sayisi"],
                     "bosluk_bolgesi_sayisi": tm["bosluk_bolgesi_sayisi"]})
    sub = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.45, wspace=0.35)
    for i, (key, lab) in enumerate((("c", "c [N·mm]"), ("arayuz_uzunlugu_mm", "katı–boşluk arayüz uzunluğu [mm]"),
                                     ("bosluk_bolgesi_sayisi", "boşluk bölgesi sayısı"))):
        ax = fig.add_subplot(sub[1, i])
        for sg in sigmas:
            v = [r[key] for r in rows if r["sigma"] == sg]
            ax.scatter([sg] * len(v), v, s=20, color=MAT_COLOR["cfrp"], edgecolor="white", lw=0.5, zorder=3)
            ax.plot([sg] * 2, [min(v), max(v)], color=MAT_COLOR["cfrp"], alpha=0.5, lw=1.5)
        med = [np.median([r[key] for r in rows if r["sigma"] == sg]) for sg in sigmas]
        ax.plot(sigmas, med, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log", base=2); ax.set_xticks(sigmas, [f"{s:g}" for s in sigmas])
        ax.set_xlabel("Fourier ölçeği σ"); ax.set_ylabel(lab); clean(ax)
    fig.suptitle("ML ablasyonu: Fourier özellik ölçeği σ (CFRP, sürekli θ, compliance-only). Üst: tohum 0 "
                 "tasarımları. Alt: 3 tohum (nokta), medyan (kesikli)", color=INK)
    fig.savefig(OUT / "F_fourier_sigma_ablasyonu.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    out["sigma_ablasyonu"] = rows


GALLERY = [("co", "continuous", "sürekli θ"), ("co", "discrete", "ayrık θ"), ("co", "qi", "quasi-izotropik"),
           ("co", "fixed0", "sabit 0°"), ("tw", "continuous", "sürekli θ + TW"), ("tw2", "discrete", "ayrık θ + TW\n(iki aşama)")]


def fig_topology(runs, out):
    fig, axes = plt.subplots(2, len(GALLERY), figsize=(14, 5.4))
    rows = []
    for i, mat in enumerate(("cfrp", "gfrp")):
        for j, (kind, mode, lab) in enumerate(GALLERY):
            r = runs[(kind, mat, mode, 0)]
            im = draw_design(axes[i, j], r)
            tm = topology_metrics(r)
            sfs = "" if r.S_max is None else f", SF·S = {r.sf * r.S_max:.2f}"
            axes[i, j].set_title(f"{lab}\nc = {r.c:.4g}{sfs}", fontsize=8.5)
            rows.append({"malzeme": mat, "durum": lab.replace("\n", " "), "c": r.c,
                         "SF_S": None if r.S_max is None else r.sf * r.S_max, **tm})
        axes[i, 0].text(-12, 50, MAT_NAME[mat], rotation=90, va="center", ha="center", fontsize=10, color=INK)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, ticks=range(5)).set_label("yerel katman sayısı (keskin)")
    fig.suptitle("Topolojiler (tohum 0, aynı kütle). Gri ton = katman sayısı, çizgiler = 1. katman fiber yönü",
                 color=INK)
    fig.savefig(OUT / "G_topoloji_galerisi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.38
    for i, mat in enumerate(("cfrp", "gfrp")):
        sel = [r for r in rows if r["malzeme"] == mat]
        bottom = np.zeros(len(sel))
        for k, shade in enumerate(("#d6d6d6", "#a8a8a8", "#6f6f6f", "#333333")):
            v = np.array([r["katman_dagilimi"][k] for r in sel])
            ax.bar(np.arange(len(sel)) + (i - 0.5) * (w + 0.03), v, w, bottom=bottom, color=shade,
                   edgecolor=MAT_COLOR[mat], lw=1.0, label=f"{k + 1} katman" if i == 0 else None)
            bottom += v
    ax.set_xticks(range(len(GALLERY)), [g[2].replace("\n", " ") for g in GALLERY], rotation=15, ha="right")
    ax.set_ylabel("dolu alan içinde pay")
    ax.set_title("Kalınlık kullanımı: dolu elemanlarda katman sayısı (sol çerçeve CFRP mavi, sağ GFRP turuncu)")
    clean(ax); ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    fig.savefig(OUT / "H_katman_dagilimi.png", dpi=200)
    plt.close(fig)
    out["topoloji"] = rows


def refine_run(run, f: int):
    """Keskin tasarımı f kat ince mesh'e taşır (her eleman f×f alt elemana; aynı geometri).
    Yük aynı 5 mm'lik kenar parçasına dağıtılır (düğüm sayısı 5/h + 1).
    """
    from dataclasses import replace as dc_replace
    from cfao.config import GeometryConfig
    from cfao.failure import failure_report
    from cfao.mesh import make_lbracket
    from cfao.optimize import DesignEvaluator
    cfg = run.data["config"]
    g0 = GeometryConfig(**cfg["geometry"])
    g = dc_replace(g0, nelx=g0.nelx * f, nely=g0.nely * f, n_load_nodes=(g0.n_load_nodes - 1) * f + 1)
    ev = DesignEvaluator(make_lbracket(g), run.ev.material, run.ev.lam, run.mode)

    def up(t):
        a = t.numpy().reshape(g0.nely, g0.nelx, *t.shape[1:])
        a = np.repeat(np.repeat(a, f, axis=0), f, axis=1)
        return torch.as_tensor(a.reshape(g.nely * g.nelx, *t.shape[1:]))
    rho, ang = up(run.rho), {k: up(v) for k, v in run.ang.items()}
    c, u = ev.compliance(rho, ang, 1.0)
    fr, S = failure_report(ev, rho, ang, u, CORNER, 10.0, 3.0)
    d = np.linalg.norm(ev.problem.mesh.elem_centers - np.asarray(CORNER), axis=1)
    from cfao.failure import constraint_mask
    mask_far = (d > 10.0) & constraint_mask(ev.problem, 3.0) & (S > 0)
    return {"h_mm": g.dx, "c": c.item(), "S_max": fr["S_max"], "S_kose_10mm": fr["S_max_kose"],
            "S_max_kose_disi": float(S[mask_far].max()) if mask_far.any() else float("nan")}


def fig_mesh(runs, out):
    cases = [(("co", "cfrp", "continuous", 0), "CFRP sürekli θ (compliance-only)"),
             (("tw", "cfrp", "continuous", 0), "CFRP sürekli θ + Tsai-Wu (kısıt merkezde)")]
    g_pt = R / "tsaiwu_gauss" / "cfrp_continuous_tsaiwu_gauss.pt"
    if g_pt.exists():   # kısıtın Gauss noktalarında okunduğu yeniden koşu (run_tsaiwu_gauss.py)
        runs[("twg", "cfrp", "continuous", 0)] = load_run(g_pt)
        cases.append((("twg", "cfrp", "continuous", 0), "CFRP sürekli θ + Tsai-Wu (kısıt Gauss'ta)"))
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for (key, lab), ls in zip(cases, ("--", "-", ":")):
        rows = [refine_run(runs[key], f) for f in (1, 2, 4)]
        res[lab] = rows
        h = [r["h_mm"] for r in rows]
        axes[0].plot(h, [r["c"] / rows[-1]["c"] for r in rows], ls=ls, marker="o", color=INK, lw=1, label=lab)
        axes[1].plot(h, [r["S_kose_10mm"] for r in rows], ls=ls, marker="o", color=INK, lw=1,
                     label=f"{lab}: iç köşe (r < 10 mm)")
        axes[1].plot(h, [r["S_max_kose_disi"] for r in rows], ls=ls, marker="s", color=MUTED, mfc="white", lw=1,
                     label=f"{lab}: köşe ve yük bölgesi dışı")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xticks([1, 0.5, 0.25], ["1", "0.5", "0.25"]); ax.invert_xaxis()
        ax.set_xlabel("eleman boyu h [mm] (aynı keskin tasarım, ince mesh'e taşındı)"); clean(ax, "both")
    axes[0].set_ylabel("c(h) / c(h = 0.25)"); axes[0].set_title("Compliance: mesh ile yakınsıyor")
    axes[1].set_ylabel("max S (SF'siz)"); axes[1].set_title("Tsai-Wu S: iç köşede mesh ile büyüyor")
    axes[1].axhline(1 / 1.5, color=OK_GREEN, lw=1)
    axes[0].legend(frameon=False, fontsize=7.5); axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "I_mesh_tekillik.png", dpi=200)
    plt.close(fig)
    out["mesh_duyarliligi"] = res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        runs = load_all()
        out = {}
        fig_comparison(runs, out)
        fig_convergence(runs, out)
        fig_gray_sharp(runs, out)
        fig_seeds_hypothesis(runs, out)
        fig_alignment(runs, out)
        fig_topology(runs, out)
        if (R / "analiz_sigma").exists():
            fig_sigma(runs, out)
        fig_mesh(runs, out)
    (OUT / "analiz.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("yazıldı:", *sorted(p.name for p in OUT.glob("*.png")))
