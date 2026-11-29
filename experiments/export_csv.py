r"""Tüm optimizasyon çıktılarını CSV olarak dışa aktarır → experiments/results/csv/"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kayit import R, load_run

OUT = R / "csv"
RUN_DIRS = ("day4", "day6", "day7_ayrik_tw", "day7_dondurulmus", "analiz_sigma", "dogrudan", "genelleme")


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.10g}"
    return v


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[fmt(v) for v in r] for r in rows])


def export_run(pt: Path) -> float:
    run = load_run(pt)
    d, ev, prob = run.data, run.ev, run.ev.problem
    rho, rho_b = d["rho"], run.rho
    with torch.no_grad():
        theta = ev.layer_theta(rho_b, run.ang)
    S = np.zeros(rho_b.shape[0]) if run.S is None else run.S
    c = run.c
    K = rho.shape[1]
    xy, passive = prob.mesh.elem_centers, np.asarray(prob.passive)
    th = np.full((rho.shape[0], K), np.nan) if theta is None else np.degrees(theta.numpy())
    rows = [[e, float(xy[e, 0]), float(xy[e, 1]), int(passive[e])]
            + [float(v) for v in rho[e]] + [int(v) for v in rho_b[e]] + [int(rho_b[e].sum())]
            + [float(v) for v in th[e]] + [float(S[e])] for e in range(rho.shape[0])]
    header = (["eleman", "x_mm", "y_mm", "pasif"] + [f"rho_gri_{k + 1}" for k in range(K)]
              + [f"rho_keskin_{k + 1}" for k in range(K)] + ["katman_sayisi"]
              + [f"theta_{k + 1}_deg" for k in range(K)] + ["S_tsai_wu"])
    rel = pt.relative_to(R).with_suffix("")
    write_csv(OUT / f"{rel}_tasarim.csv", header, rows)

    h = d["history"]
    cols = [k for k in ("compliance", "mass_ratio", "p", "p_w", "temperature", "gray", "angle_gray", "multiplier")]
    extra = h.get("extra", {})
    n = len(h["compliance"])
    names = {"compliance": "c_Nmm", "mass_ratio": "M_bolu_Myildiz", "p": "p_simp", "p_w": "p_dmo",
             "temperature": "T_softmax", "gray": "grilik_rho", "angle_gray": "grilik_aci",
             "multiplier": "lambda_kutle", "G_TW": "G_tsai_wu_normalize", "S_max": "SF_S_max",
             "alpha": "alpha_pnorm", "lam_TW": "lambda_tsai_wu"}
    hrows = [[i] + [h[k][i] for k in cols] + [extra[k][i] if i < len(extra[k]) else float("nan") for k in extra]
             for i in range(n)]
    write_csv(OUT / f"{rel}_gecmis.csv", ["iterasyon"] + [names.get(k, k) for k in cols + list(extra)], hrows)
    return c


def export_summaries():
    files = sorted(p for p in R.rglob("*.json") if OUT not in p.parents and p.parent.name != "analiz")
    for p in files:
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else [data]
        if rows and isinstance(rows[0], list):
            write_csv(OUT / "ozet" / f"{p.relative_to(R).with_suffix('')}.csv".replace("\\", "/"),
                      [f"sutun_{i}" for i in range(len(rows[0]))], rows)
            continue
        keys = list(dict.fromkeys(k for r in rows for k in r))
        write_csv(OUT / "ozet" / p.relative_to(R).with_suffix(".csv"), keys, [[r.get(k, "") for k in keys] for r in rows])
    for p in sorted(R.rglob("ozet*.csv")):
        if OUT not in p.parents and not (OUT / "ozet" / p.relative_to(R)).exists():
            (OUT / "ozet" / p.relative_to(R)).parent.mkdir(parents=True, exist_ok=True)
            (OUT / "ozet" / p.relative_to(R)).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    return len(files)


def saved_c(pt: Path):
    """Koşunun özet dosyasındaki keskin c (yoksa None)."""
    for js in [pt.with_suffix(".json"), pt.parent / "ozet.json", pt.parent / "tohumlar.json",
               pt.parent / f"{pt.stem.split('_')[0]}.json"]:
        if js.exists():
            rows = json.loads(js.read_text(encoding="utf-8"))
            rows = rows if isinstance(rows, list) else [rows]
            for r in rows:
                tag = f"{r.get('malzeme')}_{r.get('mod')}"
                cands = {tag, f"{tag}_seed{r.get('seed')}", f"{tag}_tsaiwu", f"{r.get('malzeme')}_asama{r.get('asama')}"}
                if pt.stem in cands or js == pt.with_suffix(".json"):
                    return r["c_keskin"]
    return None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    n = 0
    for sub in RUN_DIRS:
        for pt in sorted(p for p in (R / sub).glob("*.pt") if not p.stem.startswith("kosullu")):
            c = export_run(pt)
            ref = saved_c(pt)
            if ref is not None:
                assert abs(c - ref) <= 1e-8 * abs(ref), (pt.name, c, ref)
            print(f"{pt.relative_to(R)}: c = {c:.6g}" + ("" if ref is None else "  (kayıtlı c ile aynı)"))
            n += 1
    m = export_summaries()
    print(f"{n} koşu, {m} özet tablo → {OUT}")
