r"""Mesh bağımsızlık testi → experiments/results/ml/ince_mesh.csv, ince_mesh_ozet.json

Soru: fizik ayarlı CNN'in FEA optimumundan daha rijit çıkması gerçek mi, yoksa filtresiz tasarımın 50×50 Q4
mesh'indeki bir sayısal artefakt mı (dama tahtası, tek düğümlü menteşe)?
Yöntem: her test örneğinde 50×50'de ikilenmiş (kütle eşlemeli) tasarımlar her eleman factor × factor alt elemana
kopyalanarak inceltilir (geometri ve kütle aynen korunur) ve 100×100 ile 200×200 mesh'te yeniden analiz edilir.
Artefakt varsa c_model / c_opt oranı mesh inceldikçe büyümelidir.
Çalıştır: .venv\Scripts\python experiments\ml_ince_mesh.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import (fea_check, fine_evaluator, load_dataset, nearest_neighbor, refine_design,  # noqa: E402
                            sample_evaluator, split_indices, to_elements, unit_cs)
from ml_degerlendir import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "ml"
FACTORS = (2, 4)
DESIGNS = ("opt", "cnn_fizik", "cnn", "knn")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(8)
    dc, cfg = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(ROOT / "veri", dc)
    tr, _, te = split_indices(len(ds.u), cfg)
    models = {k: load_model(k, ds.passive, cfg)[0] for k in ("cnn_fizik", "cnn")}
    rows = []
    for n, i in enumerate(te):
        idx = ds.meta[i]["index"]
        ev, M = sample_evaluator(dc, idx)
        j = nearest_neighbor(ds.u, tr, i)
        fields = {"opt": (to_elements(ds.rho[i]), to_elements(ds.cs[i])),
                  "knn": (to_elements(ds.rho[j]), to_elements(ds.cs[j]))}
        with torch.no_grad():
            for k, m in models.items():
                r, c, _ = m(ds.u[i:i + 1])
                fields[k] = (to_elements(r[0]), to_elements(c[0]))
        row = {"index": idx, "material": ds.meta[i]["material"]}
        binary = {}
        for d in DESIGNS:
            rho, cs = fields[d]
            row[f"c50_{d}"], _, binary[d] = fea_check(ev, M, rho, cs)
        for fct in FACTORS:
            evf, Mf = fine_evaluator(dc, idx, fct)
            for d in DESIGNS:
                ang = unit_cs(refine_design(fields[d][1], dc.nel, fct))
                with torch.no_grad():
                    row[f"c{dc.nel * fct}_{d}"] = evf.compliance(refine_design(binary[d], dc.nel, fct), ang, 1.0)[0].item()
        rows.append(row)
        print(f"{n + 1:3d}/{len(te)} #{idx:4d} {row['material']}  " + "  ".join(
            f"{dc.nel * f}: {row[f'c{dc.nel * f}_cnn_fizik'] / row[f'c{dc.nel * f}_opt']:.3f}" for f in (1, *FACTORS)),
            flush=True)
    with open(OUT / "ince_mesh.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for mat in ("cfrp", "gfrp", "hepsi"):
        r = [x for x in rows if mat == "hepsi" or x["material"] == mat]
        summ[mat] = {f"{d}/opt @{n}": float(np.median([x[f"c{n}_{d}"] / x[f"c{n}_opt"] for x in r]))
                     for n in (dc.nel, *(dc.nel * f for f in FACTORS)) for d in DESIGNS[1:]}
        summ[mat]["opt: c200/c50 medyan"] = float(np.median([x[f"c{dc.nel * FACTORS[-1]}_opt"] / x[f"c{dc.nel}_opt"]
                                                              for x in r]))
        summ[mat]["cnn_fizik: c200/c50 medyan"] = float(np.median(
            [x[f"c{dc.nel * FACTORS[-1]}_cnn_fizik"] / x[f"c{dc.nel}_cnn_fizik"] for x in r]))
    (OUT / "ince_mesh_ozet.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
