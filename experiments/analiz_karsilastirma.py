r"""NN'nin katkısı: (J) NN'siz referansla karşılaştırma, (K) yük açısına genelleme.

Girdi: results/dogrudan, results/genelleme (run_karsilastirma.py) + day4/day6 sürekli NN koşuları.
Çıktı: results/analiz/J_nn_ve_dogrudan.png, K_genelleme.png, karsilastirma.json
Çalıştır: .venv\Scripts\python experiments\analiz_karsilastirma.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analiz import INK, MAT_COLOR, MAT_NAME, MUTED, OUT, clean, draw_design, topology_metrics
from cfao.conditional import cross_compliance, evaluator_for
from cfao.config import ConditionalConfig, NetworkConfig
from cfao.network import CFAONet
from kayit import R, Run, load_run

SEEDS = (0, 1, 2)


def nn_paths(mat):
    return [R / "day4" / f"{mat}_continuous.pt"] + [R / "day6" / f"{mat}_continuous_seed{s}.pt" for s in (1, 2)]


def best_direct_lr():
    """Öğrenme hızı CFRP tohum 0 pilotunda en düşük keskin c'ye göre seçilir."""
    pilots = {json.loads(p.read_text(encoding="utf-8"))["lr"]: json.loads(p.read_text(encoding="utf-8"))["c_keskin"]
              for p in (R / "dogrudan").glob("cfrp_r2.5_lr*_seed0.json")}
    return min(pilots, key=pilots.get), pilots


def direct_paths(mat, lr, radius=2.5):
    return [R / "dogrudan" / f"{mat}_r{radius:g}_lr{lr:g}_seed{s}.pt" for s in SEEDS]


def fiber_roughness(run: Run) -> float:
    """Komşu dolu elemanlar arasında 1. katman fiber açısı farkının ortalaması (derece, mod 180°)."""
    mesh = run.ev.problem.mesh
    th = run.ev.layer_theta(run.rho, run.ang)[:, 0].numpy().reshape(mesh.nely, mesh.nelx)
    solid = (run.rho.numpy()[:, 0] > 0.5).reshape(mesh.nely, mesh.nelx)
    diffs = []
    for a, b, m in ((th[:, 1:], th[:, :-1], solid[:, 1:] & solid[:, :-1]),
                    (th[1:], th[:-1], solid[1:] & solid[:-1])):
        d = np.remainder(a - b, np.pi)[m]
        diffs.append(np.minimum(d, np.pi - d))
    return float(np.degrees(np.concatenate(diffs).mean()))


def meta(run: Run) -> dict:
    """Koşunun özet satırı: kendi .json'u, yoksa day4/ozet.json veya day6/tohumlar.json'daki satırı."""
    own = run.path.with_suffix(".json")
    if own.exists():
        return json.loads(own.read_text(encoding="utf-8"))
    seed = run.data["config"]["network"]["seed"]
    src = R / "day4" / "ozet.json" if seed == 0 else R / "day6" / "tohumlar.json"
    for r in json.loads(src.read_text(encoding="utf-8")):
        if r["malzeme"] == run.material and r["mod"] == run.mode and r.get("seed", 0) == seed:
            return r
    raise KeyError(run.path)


def mass_matched_c(run: Run) -> tuple[float, float]:
    """Eşik t, keskin kütle M* ile eşleşecek şekilde seçilir (M(ρ_gri > t) ≤ M*, en büyük kütle). (c, t)."""
    M_star = meta(run)["M*_g"] / 1e3
    rho = run.data["rho"]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        t = 0.5 * (lo + hi)
        if run.ev.mass((rho > t).to(rho.dtype)).item() > M_star:
            lo = t
        else:
            hi = t
    rho_b = (rho > hi).to(rho.dtype)
    return run.ev.compliance(rho_b, run.ang, 1.0)[0].item(), hi


def n_params(run: Run) -> int:
    if run.data["config"]["optim"].get("parametrization", "nn") == "direct":
        K = run.rho.shape[1]
        return run.rho.shape[0] * K * 3
    cfg = NetworkConfig(**run.data["config"]["network"])
    return sum(p.numel() for p in CFAONet(run.rho.shape[1], cfg, 0.2).parameters())


def summarize(runs):
    c = np.array([r.c for r in runs])
    mm = [mass_matched_c(r) for r in runs]
    cm = np.array([m[0] for m in mm])
    js = [meta(r) for r in runs]
    return {"c": c.tolist(), "c_min": float(c.min()), "c_medyan": float(np.median(c)), "c_max": float(c.max()),
            "tohum_yayilimi_max_bolu_min": float(c.max() / c.min()),
            "c_kutle_esit": cm.tolist(), "c_kutle_esit_medyan": float(np.median(cm)),
            "kutle_esit_esik": [m[1] for m in mm],
            "M_keskin_bolu_Myildiz": [j["M_keskin/M*"] for j in js],
            "grilik": [j["grilik"] for j in js],
            "hizalanma_deg": [j["hizalanma_deg"] for j in js],
            "fiber_puruzluluk_deg": [fiber_roughness(r) for r in runs],
            "ada_payi": [topology_metrics(r)["ada_payi"] for r in runs],
            "bosluk_bolgesi": [topology_metrics(r)["bosluk_bolgesi_sayisi"] for r in runs],
            "parametre_sayisi": n_params(runs[0]),
            "sure_s": [j["sure_s"] for j in js], "gri_keskin_fark": [
                (j["c_keskin"] - j["c_gri"]) / j["c_gri"] for j in js]}


def fig_direct(out):
    lr, pilots = best_direct_lr()
    out["dogrudan_lr_pilot"] = pilots
    out["dogrudan_lr"] = lr
    runs = {(kind, m): [load_run(p) for p in (nn_paths(m) if kind == "nn" else direct_paths(m, lr))]
            for kind in ("nn", "dogrudan") for m in ("cfrp", "gfrp")}
    out["nn_ve_dogrudan"] = {f"{k}_{m}": summarize(v) for (k, m), v in runs.items()}

    fig = plt.figure(figsize=(12, 7.2))
    a1 = fig.add_axes([0.06, 0.58, 0.26, 0.34])
    a2 = fig.add_axes([0.40, 0.58, 0.26, 0.34])
    a3 = fig.add_axes([0.74, 0.58, 0.24, 0.34])
    labels = ["NN (Fourier MLP)", "doğrudan + filtre"]
    for j, m in enumerate(("cfrp", "gfrp")):
        for i, kind in enumerate(("nn", "dogrudan")):
            s = out["nn_ve_dogrudan"][f"{kind}_{m}"]
            x = i + (j - 0.5) * 0.3
            mk = "o" if kind == "nn" else "s"
            a1.scatter([x] * 3, np.array(s["c"]) / out["nn_ve_dogrudan"][f"nn_{m}"]["c_medyan"], color=MAT_COLOR[m],
                       marker=mk, s=28, edgecolor="white", lw=0.6, zorder=3)
            a2.scatter([x] * 3, s["fiber_puruzluluk_deg"], color=MAT_COLOR[m], marker=mk, s=28, edgecolor="white",
                       lw=0.6, zorder=3)
            a3.scatter([x] * 3, s["ada_payi"], color=MAT_COLOR[m], marker=mk, s=28, edgecolor="white", lw=0.6,
                       zorder=3, label=MAT_NAME[m] if i == 0 else None)
    for ax, t in ((a1, "c / medyan c(NN)  (küçük = rijit)"), (a2, "fiber açısı pürüzlülüğü [°]\n(komşu elemanlar)"),
                  (a3, "ana parçaya bağlı olmayan\nkatı malzeme payı")):
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(t, fontsize=9)
        clean(ax)
    a1.axhline(1.0, color=MUTED, lw=0.6)
    a3.legend(frameon=False, fontsize=7.5)
    best = {k: min(runs[(k, "cfrp")], key=lambda r: r.c) for k in ("nn", "dogrudan")}
    for i, (k, lab) in enumerate((("nn", labels[0]), ("dogrudan", labels[1]))):
        ax = fig.add_axes([0.08 + i * 0.47, 0.03, 0.40, 0.46])
        draw_design(ax, best[k], stride=3)
        ax.set_title(f"CFRP, {lab}: en iyi tohum, c = {best[k].c:.1f} N·mm", fontsize=9, color=INK)
    fig.suptitle(f"NN ve NN'siz klasik parametrizasyon: aynı FEA, kütle ve Adam (doğrudan: r = 2.5 mm, lr = {lr:g}); "
                 "nokta = bir tohum", color=INK, fontsize=10)
    fig.savefig(OUT / "J_nn_ve_dogrudan.png", dpi=200)
    plt.close(fig)


VERSIONS = [("kosullu", "v1: φ yalnız ek girdi"), ("kosullu_fourier0.25", "v2: φ Fourier fazında, σ_φ = 0.25"),
            ("kosullu_fourier0.5", "v2: φ Fourier fazında, σ_φ = 0.5")]


def cfg_from_dict(d):
    from cfao.config import GeometryConfig, LaminateConfig, OptimConfig, ProjectConfig
    lam = {**d["laminate"], "discrete_angles_deg": tuple(d["laminate"]["discrete_angles_deg"])}
    return ProjectConfig(geometry=GeometryConfig(**d["geometry"]), laminate=LaminateConfig(**lam),
                         optim=OptimConfig(**d["optim"]), material_key=d["material_key"])


def gen_version(tag, cfg, ind, phis, cc):
    G = R / "genelleme"
    kj = json.loads((G / f"{tag}.json").read_text(encoding="utf-8"))
    kd = torch.load(G / f"{tag}.pt", weights_only=False)
    cond = {r["phi_deg"]: r for r in kj["satirlar"]}
    D = kd["designs"]
    r0, a0 = D[0.0]["rho_sharp"], D[0.0]["ang_sharp"]
    rows = []
    for phi in phis:
        r = {"phi_deg": phi, "kume": cond[phi]["kume"], "c_bireysel": ind[phi].c, "c_kosullu": cond[phi]["c_keskin"],
             "kosullu_bolu_bireysel": cond[phi]["c_keskin"] / ind[phi].c,
             "hizalanma_kosullu_deg": cond[phi]["hizalanma_deg"],
             "rho_farki_phi0_tasarimina_gore": (D[phi]["rho_sharp"] != r0).any(1).double().mean().item(),
             "c_phi0_tasarimi": cross_compliance(r0, a0, cfg, phi)}
        if r["kume"] == "test":
            nb = [p for p in cc.phi_train_deg if abs(p - phi) == 15.0]
            r["c_komsu_tasarim"] = min(cross_compliance(ind[p].rho, ind[p].ang, cfg, phi) for p in nb)
            r["komsu_bolu_bireysel"] = r["c_komsu_tasarim"] / ind[phi].c
        rows.append(r)
    h = kd["history"]["compliance"]
    return {"satirlar": rows, "sure_s": kj["sure_s"], "egitim_kaybi_son20": float(np.mean(h[-20:])),
            "cond_sigma": kd["conditional"].get("cond_sigma"), "designs": D}


def fig_generalization(out):
    G = R / "genelleme"
    cc = ConditionalConfig()
    phis = sorted(cc.phi_train_deg + cc.phi_test_deg)
    ind = {phi: load_run(G / f"bireysel_phi{phi:g}.pt") for phi in phis}
    cfg = cfg_from_dict(torch.load(G / "kosullu.pt", weights_only=False)["config"])
    vers = {tag: gen_version(tag, cfg, ind, phis, cc) for tag, _ in VERSIONS if (G / f"{tag}.json").exists()}
    sel = min(vers, key=lambda t: vers[t]["egitim_kaybi_son20"])
    t_ind = sum(json.loads((G / f"bireysel_phi{p:g}.json").read_text(encoding="utf-8"))["sure_s"] for p in phis)
    out["genelleme"] = {"surumler": {t: {k: v for k, v in d.items() if k != "designs"} for t, d in vers.items()},
                        "secilen_surum": sel, "secim_olcutu": "eğitim kaybı (son 20 iterasyon ortalaması); test açıları kullanılmadı",
                        "satirlar": vers[sel]["satirlar"], "sure_kosullu_s": vers[sel]["sure_s"],
                        "sure_bireysel_toplam_s": t_ind, "egitim_acilari": list(cc.phi_train_deg),
                        "test_acilari": list(cc.phi_test_deg)}
    rows, label = vers[sel]["satirlar"], dict(VERSIONS)[sel]
    v1 = vers["kosullu"]["satirlar"]

    fig = plt.figure(figsize=(13, 7.8))
    ax = fig.add_axes([0.06, 0.56, 0.38, 0.35])
    ax.plot(phis, [ind[p].c for p in phis], color=INK, lw=1.0, marker="o", ms=4,
            label="ayrı optimizasyon (her açı için bir NN)")
    tr = [r for r in rows if r["kume"] == "egitim"]
    te = [r for r in rows if r["kume"] == "test"]
    ax.scatter([r["phi_deg"] for r in tr], [r["c_kosullu"] for r in tr], color=MAT_COLOR["cfrp"], s=36, zorder=3,
               label=f"tek ağ ({label.split(':')[0]}), eğitim açısı")
    ax.scatter([r["phi_deg"] for r in te], [r["c_kosullu"] for r in te], color=MAT_COLOR["cfrp"], marker="*", s=120,
               zorder=3, edgecolor="white", lw=0.5, label=f"tek ağ ({label.split(':')[0]}), görülmemiş açı")
    ax.scatter([r["phi_deg"] for r in te], [r["c_komsu_tasarim"] for r in te], color=MUTED, marker="x", s=30, zorder=3,
               label="en yakın eğitim açısının ayrı tasarımı")
    ax.set_xlabel("yük açısı φ [°]  (0 = aşağı, + = dışa doğru)")
    ax.set_ylabel("compliance c [N·mm] (keskin, NN'siz)")
    ax.set_xticks(phis)
    clean(ax)
    ax.legend(frameon=False, fontsize=7)
    x = np.arange(len(phis))
    ax2 = fig.add_axes([0.51, 0.56, 0.22, 0.35])
    ax2.bar(x - 0.2, [r["kosullu_bolu_bireysel"] for r in v1], 0.38, color="#c9c9c4", label="v1")
    ax2.bar(x + 0.2, [r["kosullu_bolu_bireysel"] for r in rows], 0.38, color=MAT_COLOR["cfrp"], label=label.split(":")[0])
    ax2.axhline(1.0, color=MUTED, lw=0.6)
    ax2.set_xticks(x, [f"{p:g}°" + ("*" if r["kume"] == "test" else "") for p, r in zip(phis, rows)], fontsize=7.5)
    ax2.set_title("c(tek ağ) / c(ayrı optimizasyon)\n* = görülmemiş açı", fontsize=9)
    ax2.legend(frameon=False, fontsize=7)
    clean(ax2)
    ax3 = fig.add_axes([0.78, 0.56, 0.2, 0.35])
    ax3.bar(x - 0.2, [100 * r["rho_farki_phi0_tasarimina_gore"] for r in v1], 0.38, color="#c9c9c4", label="v1")
    ax3.bar(x + 0.2, [100 * r["rho_farki_phi0_tasarimina_gore"] for r in rows], 0.38, color=MAT_COLOR["cfrp"],
            label=label.split(":")[0])
    ax3.set_xticks(x, [f"{p:g}°" for p in phis], fontsize=7.5)
    ax3.set_title("tasarım açıya uyum sağlıyor mu?\nφ = 0 tasarımından farklı eleman [%]", fontsize=9)
    ax3.legend(frameon=False, fontsize=7)
    clean(ax3)
    for i, phi in enumerate(cc.phi_test_deg):
        a = fig.add_axes([0.05 + i * 0.32, 0.03, 0.27, 0.42])
        ev = evaluator_for(cfg, phi)
        d = vers[sel]["designs"][phi]
        r = next(r for r in rows if r["phi_deg"] == phi)
        run = Run(G / f"{sel}.pt", {"rho_sharp": d["rho_sharp"], "ang_sharp": d["ang_sharp"]}, ev, "cfrp",
                  "continuous", r["c_kosullu"], None, None, None, 1.5)
        draw_design(a, run, stride=3)
        f = ev.problem.force.reshape(-1, 2).sum(0)
        a.annotate("", xy=(100 + 12 * f[0] / 100, 30 + 12 * f[1] / 100), xytext=(100, 30),
                   arrowprops=dict(arrowstyle="->", color=MAT_COLOR["gfrp"], lw=1.4), annotation_clip=False)
        a.set_title(f"tek ağ, görülmemiş φ = {phi:g}°: c = {r['c_kosullu']:.1f}\n"
                    f"(ayrı optimizasyon: {ind[phi].c:.1f})", fontsize=8.5, color=INK)
    fig.suptitle(f"Genelleme: tek ağ, {len(cc.phi_train_deg)} yük açısında eğitildi "
                 f"({', '.join(f'{p:g}°' for p in cc.phi_train_deg)}); CFRP, sürekli θ. Gösterilen: {label} "
                 "(eğitim kaybına göre seçildi)", color=INK, fontsize=10)
    fig.savefig(OUT / "K_genelleme.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}
    with torch.no_grad():
        fig_direct(out)
    fig_generalization(out)
    (OUT / "karsilastirma.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])
