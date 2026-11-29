"""L-braket koşuları (Gün 4: compliance-only, Gün 5–6: Tsai-Wu kısıtlı)."""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import (MATERIALS, ProjectConfig, compliance_only_config, frozen_angle_configs,
                         tsai_wu_config)
from cfao.failure import TsaiWuConstraint, failure_report
from cfao.mesh import make_lbracket
from cfao.optimize import DesignEvaluator, optimize
from cfao.postprocess import plot_design, plot_history, principal_alignment, reanalyze

RESULTS = Path(__file__).resolve().parent / "results"
MODES = ("continuous", "discrete", "fixed0", "qi")


def run_case(cfg: ProjectConfig, out: Path, tag: str, extra_loss=None, post=None, res=None):
    """res verilirse optimizasyon atlanır (önceden koşulmuş sonuç yalnızca analiz/kaydedilir)."""
    prob = make_lbracket(cfg.geometry)
    if res is None:
        res = optimize(prob, cfg.material, cfg.laminate, cfg.network, cfg.optim, verbose=False,
                       extra_loss=extra_loss)
    rep = reanalyze(res)
    row = {
        "malzeme": cfg.material_key, "mod": cfg.optim.angle_mode, "iter": res.iterations,
        "sure_s": round(res.seconds, 1),
        "c_gri": rep.compliance_gray, "c_keskin": rep.compliance_sharp,
        "M*_g": 1e3 * rep.target_mass, "M_keskin/M*": rep.mass_sharp / rep.target_mass,
        "V*/V_dolu": rep.target_mass / res.evaluator.full_mass(),
        "grilik": res.history.gray[-1], "aci_grilik": res.history.angle_gray[-1],
        "bosluk_orani": (rep.rho_sharp[torch.as_tensor(~prob.passive)].sum(1) == 0).double().mean().item(),
        "hizalanma_deg": principal_alignment(res, rep.rho_sharp, rep.u_sharp, rep.ang_sharp),
    }
    field, label = None, ""
    if post is not None:
        more, field, label = post(res, rep)
        row.update(more)
    plot_design(res, rep.rho_sharp, out / f"{tag}.png",
                f"{cfg.material.name}, {cfg.optim.angle_mode} (keskin, c = {rep.compliance_sharp:.4g} N·mm)",
                ang=rep.ang_sharp, field=field, field_label=label)
    plot_history(res, out / f"{tag}_gecmis.png", tag)
    torch.save({"rho": res.rho, "ang": res.ang, "rho_sharp": rep.rho_sharp, "ang_sharp": rep.ang_sharp,
                "history": asdict(res.history), "config": asdict(cfg)}, out / f"{tag}.pt")
    return row


def write_summary(rows, out: Path):
    keys = list(rows[0].keys())
    lines = [",".join(keys)] + [",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k])
                                         for k in keys) for r in rows]
    (out / "ozet.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "ozet.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def hypothesis_table(rows):
    """c(sabit 0°)/c(optimize θ) ve c(QI)/c(optimize θ), malzeme başına."""
    lines = []
    for m in MATERIALS:
        by = {r["mod"]: r["c_keskin"] for r in rows if r["malzeme"] == m}
        if "continuous" in by:
            line = f"{m}: E1/E2 = {MATERIALS[m].E1 / MATERIALS[m].E2:.2f}"
            for ref in ("fixed0", "qi", "discrete"):
                if ref in by:
                    line += f"   c({ref})/c(sürekli) = {by[ref] / by['continuous']:.3f}"
            lines.append(line)
    return "\n".join(lines)


def keep_other_materials(path: Path, mats) -> list:
    """Var olan özet satırlarından, yeniden koşulmayacak malzemelerinkini korur."""
    if not path.exists():
        return []
    return [r for r in json.loads(path.read_text(encoding="utf-8")) if r["malzeme"] not in mats]


def day4(mats=("cfrp", "gfrp")):
    out = RESULTS / "day4"
    out.mkdir(parents=True, exist_ok=True)
    rows = keep_other_materials(out / "ozet.json", mats)
    for mat in mats:
        for mode in MODES:
            cfg = compliance_only_config(mat, mode)
            rows.append(run_case(cfg, out, f"{mat}_{mode}"))
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            write_summary(rows, out)
    txt = hypothesis_table(rows)
    print(txt)
    (out / "hipotez.txt").write_text(txt + "\n", encoding="utf-8")


CORNER = (40.0, 40.0)


def stress_post(cfg: ProjectConfig):
    """run_case için: keskin tasarımın Tsai-Wu raporu + S alanı (gerçek yükte, SF'siz)."""
    def post(res, rep):
        fr, S = failure_report(res.evaluator, rep.rho_sharp, rep.ang_sharp, rep.u_sharp, CORNER,
                               cfg.stress.corner_radius, cfg.stress.exclude_load_radius)
        more = {"S_max": fr["S_max"], "SF*S_max": cfg.stress.safety_factor * fr["S_max"],
                "FI_max": fr["FI_max"], "S_kose": fr["S_max_kose"], "S_max_yuk_bolgesi_dahil": fr["S_max_tum"],
                "kritik_x": fr["kritik_xy"][0], "kritik_y": fr["kritik_xy"][1]}
        return more, S, "S = 1/R (Tsai-Wu)"
    return post


def reanalyze_saved(path: Path, cfg: ProjectConfig) -> dict:
    """Kaydedilmiş keskin tasarımı (NN'siz) saf FEA ile analiz et: c ve Tsai-Wu."""
    d = torch.load(path, weights_only=False)
    prob = make_lbracket(cfg.geometry)
    ev = DesignEvaluator(prob, cfg.material, cfg.laminate, cfg.optim.angle_mode)
    with torch.no_grad():
        c, u = ev.compliance(d["rho_sharp"], d["ang_sharp"], 1.0)
    row = {"malzeme": cfg.material_key, "mod": cfg.optim.angle_mode, "kisit": "yok", "c_keskin": c.item()}
    if cfg.optim.angle_mode != "qi":
        fr, _ = failure_report(ev, d["rho_sharp"], d["ang_sharp"], u, CORNER, cfg.stress.corner_radius,
                               cfg.stress.exclude_load_radius)
        row.update({"S_max": fr["S_max"], "SF*S_max": cfg.stress.safety_factor * fr["S_max"],
                    "FI_max": fr["FI_max"], "S_kose": fr["S_max_kose"], "kritik_x": fr["kritik_xy"][0],
                    "kritik_y": fr["kritik_xy"][1]})
    return row


def day6():
    """Tam Gün 6 (compliance-only Tsai-Wu değerlendirmesi + kısıtlı koşular + tohumlar)."""
    day6_eval()
    day6_tw()
    day6_seeds(("continuous", "discrete", "fixed0"))


def day6_eval():
    out = RESULTS / "day6"
    out.mkdir(parents=True, exist_ok=True)

    before = []
    for mat in ("cfrp", "gfrp"):
        for mode in MODES:
            cfg = ProjectConfig(material_key=mat)
            cfg.optim = replace(cfg.optim, angle_mode=mode)
            before.append(reanalyze_saved(RESULTS / "day4" / f"{mat}_{mode}.pt", cfg))
            print(before[-1], flush=True)
    (out / "compliance_only_tsai_wu.json").write_text(json.dumps(before, indent=1, ensure_ascii=False), encoding="utf-8")


def day6_tw(mats=("cfrp", "gfrp")):
    """Tsai-Wu kısıtlı koşular ("sonra"). Kütle projeksiyonla tam (mass_mode="projection")."""
    out = RESULTS / "day6"
    out.mkdir(parents=True, exist_ok=True)
    rows = keep_other_materials(out / "ozet.json", mats)
    for mat in mats:
        for mode in ("continuous", "discrete"):
            cfg = tsai_wu_config(mat, mode)
            tw = TsaiWuConstraint.from_config(cfg.material, cfg.stress, cfg.optim.al_every)
            row = run_case(cfg, out, f"{mat}_{mode}_tsaiwu", extra_loss=tw, post=stress_post(cfg))
            row["kisit"] = "Tsai-Wu"
            row["kisit_saglandi"] = bool(row["SF*S_max"] <= 1.0 + 1e-3)
            rows.append(row)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            write_summary(rows, out)


def day6_seeds(modes, mats=("cfrp", "gfrp"), redo=False):
    """Tohum duyarlılığı (compliance-only; yerel optimum kontrolü). Tohum 0 = Gün 4 koşusu.
    redo=True: mats malzemelerinin kayıtlı tohum koşuları silinip yeniden koşulur.
    """
    out = RESULTS / "day6"
    path = out / "tohumlar.json"
    seeds = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if redo:
        seeds = [r for r in seeds if r["malzeme"] not in mats]
    done = {(r["malzeme"], r["mod"], r["seed"]) for r in seeds}
    for mat, mode, seed in [(m, md, sd) for md in modes for m in mats for sd in (1, 2)]:
        if (mat, mode, seed) in done:
            continue
        cfg = compliance_only_config(mat, mode, seed)
        seeds.append(run_case(cfg, out, f"{mat}_{mode}_seed{seed}"))
        seeds[-1]["seed"] = seed
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in seeds[-1].items()}, flush=True)
        path.write_text(json.dumps(seeds, indent=1, ensure_ascii=False), encoding="utf-8")


def day7_discrete_tw(mat: str, t_iters: int, lr_factor: float = 1.0, t_end: float | None = None,
                     n_iter: int | None = None, interp: str = "index"):
    """Ayrık mod + Tsai-Wu, yavaş soğuma denemesi (Gün 7)."""
    out = RESULTS / "day7_ayrik_tw"
    out.mkdir(parents=True, exist_ok=True)
    cfg = tsai_wu_config(mat, "discrete")
    cfg.optim.t_iters = t_iters
    cfg.stress.lr_factor = lr_factor
    if t_end is not None:
        cfg.optim.t_end = t_end
    if n_iter is not None:
        cfg.optim.n_iter = n_iter
    cfg.stress.dmo_interp = interp
    tw = TsaiWuConstraint.from_config(cfg.material, cfg.stress, cfg.optim.al_every)
    if interp == "stress":
        tag = f"{mat}_discrete_tsaiwu_t{t_iters}_n{cfg.optim.n_iter}_stres"
    else:
        tag = f"{mat}_discrete_tsaiwu_t{t_iters}_n{cfg.optim.n_iter}_{interp}_lr{lr_factor:g}_T{cfg.optim.t_end:g}"
    row = run_case(cfg, out, tag, extra_loss=tw, post=stress_post(cfg))
    row.update({"kisit": "Tsai-Wu", "t_iters": t_iters, "kisit_saglandi": bool(row["SF*S_max"] <= 1.0 + 1e-3)})
    (out / f"{tag}.json").write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def day7_frozen(mat: str):
    """İki aşamalı ayrık Tsai-Wu: aşama 1 olağan ayrık koşu, aşama 2 açılar argmax'ta sabit."""
    from cfao.postprocess import sharpen
    out = RESULTS / "day7_dondurulmus"
    out.mkdir(parents=True, exist_ok=True)
    c1, c2 = frozen_angle_configs(mat)
    prob = make_lbracket(c1.geometry)
    tw = TsaiWuConstraint.from_config(c1.material, c1.stress, c1.optim.al_every)
    res1 = optimize(prob, c1.material, c1.laminate, c1.network, c1.optim, verbose=False, extra_loss=tw)
    row1 = run_case(c1, out, f"{mat}_asama1", post=stress_post(c1), res=res1)
    _, ang_fixed = sharpen(res1.rho, res1.ang)
    ang_fixed = {k: v.detach() for k, v in ang_fixed.items()}

    tw.start, tw.ramp = c2.stress.start_iter, c2.stress.ramp_iters
    lam1 = tw.lam
    res2 = optimize(prob, c2.material, c2.laminate, c2.network, c2.optim, verbose=False, extra_loss=tw,
                    init_net=res1.net, fixed_ang=ang_fixed)
    assert torch.equal(res2.ang["w"], ang_fixed["w"])
    row2 = run_case(c2, out, f"{mat}_asama2", post=stress_post(c2), res=res2)
    rows = []
    for ph, r, res in ((1, row1, res1), (2, row2, res2)):
        r.update({"asama": ph, "kisit": "Tsai-Wu", "kisit_saglandi": bool(r["SF*S_max"] <= 1.0 + 1e-3),
                  "son_G_TW": res.history.extra["G_TW"][-1]})
        rows.append(r)
    rows[1]["lam_TW_baslangic"] = lam1
    (out / f"{mat}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


def sigma_ablation(sigma: float, seed: int):
    """ML ablasyonu: Fourier özellik ölçeği σ'nın topolojiye etkisi (CFRP, sürekli, compliance-only)."""
    out = RESULTS / "analiz_sigma"
    out.mkdir(parents=True, exist_ok=True)
    cfg = compliance_only_config("cfrp", "continuous", seed)
    cfg.network.fourier_sigma = sigma
    tag = f"cfrp_continuous_sigma{sigma:g}_seed{seed}"
    row = run_case(cfg, out, tag)
    row.update({"sigma": sigma, "seed": seed})
    (out / f"{tag}.json").write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "day7_discrete_tw":
        a = sys.argv[2:] + [None] * 6
        day7_discrete_tw(a[0], int(a[1]), float(a[2] or 1.0), a[3] and float(a[3]), a[4] and int(a[4]),
                         a[5] or "index")
        sys.exit()
    if sys.argv[1] == "sigma":
        sigma_ablation(float(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "day7_frozen":
        day7_frozen(sys.argv[2])
        sys.exit()
    if sys.argv[1] == "yeniden":
        m = (sys.argv[3],)
        {"day4": lambda: day4(m), "day6_tw": lambda: day6_tw(m),
         "day6_seeds": lambda: day6_seeds(("continuous", "discrete", "fixed0"), m, redo=True)}[sys.argv[2]]()
        sys.exit()
    {"day4": day4, "day6": day6, "day6_eval": day6_eval, "day6_tw": day6_tw,
     "day6_seeds": lambda: day6_seeds(("continuous", "discrete", "fixed0"))}[sys.argv[1]]()
