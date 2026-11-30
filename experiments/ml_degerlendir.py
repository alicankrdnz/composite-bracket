r"""Eğitilmiş modellerin test kümesinde SAF FEA ile değerlendirilmesi → experiments/results/ml/

Her test örneği için (eğitimde hiç görülmedi):
  c_ref     : FEA optimumu (gerçek ρ, θ), ortak kütle eşlemeli ikileme protokolüyle yeniden analiz
  c_<m>     : model tahmini (ρ, θ) → aynı protokol → FEA
  c_<m>_rho : tahmini ρ + gerçek θ   (yalnızca topoloji hatasının bedeli)
  c_<m>_teta: gerçek ρ + tahmini θ   (yalnızca fiber açısı hatasının bedeli)
  c_knn     : en yakın eğitim örneğinin tasarımı (aynı malzeme) — "öğrenmesiz" taban çizgisi
  c_qi, c_0 : gerçek topoloji + quasi-izotropik / sabit 0° laminat (fiber optimizasyonunun değeri)
Raporlanan tüm c değerleri ikili tasarımların FEA analizinden gelir; ağın log c başlığı ayrıca ölçülür.
Çalıştır: .venv\Scripts\python experiments\ml_degerlendir.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import (K, CNNSurrogate, MLPSurrogate, angle_error_deg, data_ambiguity, fea_check,  # noqa: E402
                            load_dataset, nearest_neighbor, sample_evaluator, split_indices, to_elements,
                            topology_iou)

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "ml"
# Fizik ince ayarlı model (ml_fizik.py) varsa değerlendirmeye otomatik girer.
MODELS = tuple(k for k in ("mlp", "cnn", "mlp_fizik", "cnn_fizik") if (OUT / f"{k}.pt").exists())


def load_model(kind: str, passive, cfg: SurrogateConfig):
    """kind: "cnn", "mlp" veya fizik ince ayarlı "cnn_fizik", "mlp_fizik"."""
    ck = torch.load(OUT / f"{kind}.pt", weights_only=False)
    m = CNNSurrogate(passive, cfg.cnn_channels) if kind.startswith("cnn") else MLPSurrogate(passive, cfg.mlp_hidden)
    m.load_state_dict(ck["state"])
    return m.eval(), ck["logc_stats"]


def summarize(rows: list[dict]) -> dict:
    out = {}
    for mat in ("cfrp", "gfrp", "hepsi"):
        r = [x for x in rows if mat == "hepsi" or x["material"] == mat]
        ref = np.array([x["c_ref"] for x in r])
        s = {"n": len(r), "c_veri/c_ref_medyan": float(np.median([x["c_veri"] / x["c_ref"] for x in r])),
             "qi/ref_medyan": float(np.median([x["c_qi"] / x["c_ref"] for x in r])),
             "sabit0/ref_medyan": float(np.median([x["c_0"] / x["c_ref"] for x in r]))}
        for key in [f"c_{m}{suf}" for m in MODELS for suf in ("", "_rho", "_teta")] + ["c_knn"]:
            q = np.array([x[key] for x in r]) / ref
            s[key] = {"medyan": float(np.median(q)), "ortalama": float(q.mean()), "p90": float(np.quantile(q, 0.9)),
                      "maks": float(q.max()), "min": float(q.min()), "%5_icinde": float((q <= 1.05).mean()),
                      "%10_icinde": float((q <= 1.10).mean())}
        for m in MODELS:
            lc = np.array([x[f"logc_{m}"] for x in r])
            lr = np.log(ref)
            s[f"{m}_iou_medyan"] = float(np.median([x[f"iou_{m}"] for x in r]))
            s[f"{m}_aci_hatasi_medyan_deg"] = float(np.median([x[f"aci_{m}"] for x in r]))
            s[f"{m}_logc_R2"] = float(1 - ((lc - lr) ** 2).sum() / ((lr - lr.mean()) ** 2).sum())
            s[f"{m}_c_tahmin_hatasi_medyan_%"] = float(100 * np.median(np.abs(np.exp(lc) / ref - 1)))
            s[f"{m}_kutle_orani_aralik"] = [float(min(x[f"M_{m}"] for x in r)), float(max(x[f"M_{m}"] for x in r))]
        out[mat] = s
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(8)
    dc, cfg = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(ROOT / "veri", dc)
    tr, va, te = split_indices(len(ds.u), cfg)
    models = {k: load_model(k, ds.passive, cfg) for k in MODELS}
    rows = []
    for n, i in enumerate(te):
        meta = ds.meta[i]
        ev, M_star = sample_evaluator(dc, meta["index"])
        ev_qi, _ = sample_evaluator(dc, meta["index"], "qi")
        ev_0, _ = sample_evaluator(dc, meta["index"], "fixed0")
        rho_t, cs_t = to_elements(ds.rho[i]), to_elements(ds.cs[i])
        c_ref, M_ref, rb_ref = fea_check(ev, M_star, rho_t, cs_t)
        row = {"index": meta["index"], "material": meta["material"], "phi_deg": meta["phi_deg"],
               "mass_fraction": meta["mass_fraction"], "c_veri": meta["c_keskin"], "c_ref": c_ref, "M_ref": M_ref,
               "c_qi": fea_check(ev_qi, M_star, rho_t)[0], "c_0": fea_check(ev_0, M_star, rho_t)[0]}
        j = nearest_neighbor(ds.u, tr, i)
        row["knn_index"] = ds.meta[j]["index"]
        row["c_knn"] = fea_check(ev, M_star, to_elements(ds.rho[j]), to_elements(ds.cs[j]))[0]
        for k, (m, (mu, sd)) in models.items():
            t0 = time.perf_counter()
            with torch.no_grad():
                rho_p, cs_p, lc = m(ds.u[i:i + 1])
            row[f"t_{k}_s"] = time.perf_counter() - t0
            rho_p, cs_p = to_elements(rho_p[0]), to_elements(cs_p[0])
            t0 = time.perf_counter()
            row[f"c_{k}"], row[f"M_{k}"], rb = fea_check(ev, M_star, rho_p, cs_p)
            row["t_fea_s"] = time.perf_counter() - t0
            row[f"c_{k}_rho"] = fea_check(ev, M_star, rho_p, cs_t)[0]
            row[f"c_{k}_teta"] = fea_check(ev, M_star, rho_t, cs_p)[0]
            row[f"logc_{k}"] = lc.item() * 1.0
            row[f"iou_{k}"] = topology_iou(rb, rb_ref)
            both = ((rb > 0.5) & (rb_ref > 0.5)).T.reshape(K, dc.nel, dc.nel)
            row[f"aci_{k}"] = angle_error_deg(torch.cat([cs_p[:, :K].T, cs_p[:, K:].T]).reshape(2 * K, dc.nel, dc.nel),
                                              ds.cs[i], both)
        row["sure_optimizasyon_s"] = float(np.load(ROOT / "veri" / f"ornek_{meta['index']:04d}.npz")["sure_s"])
        rows.append(row)
        print(f"{n + 1:3d}/{len(te)} #{meta['index']:4d} {meta['material']}  ref {c_ref:8.3f}  "
              + "  ".join(f"{k} {row['c_' + k] / c_ref:.3f}" for k in (*MODELS, "knn")), flush=True)
    with open(OUT / "test_sonuclari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows)
    summ["zaman"] = {"optimizasyon_medyan_s": float(np.median([r["sure_optimizasyon_s"] for r in rows])),
                     **{f"{k}_cikarim_medyan_s": float(np.median([r[f"t_{k}_s"] for r in rows])) for k in MODELS},
                     "fea_dogrulama_medyan_s": float(np.median([r["t_fea_s"] for r in rows]))}
    amb = data_ambiguity(ds)
    summ["veri_belirsizligi"] = {}
    for mat in ("cfrp", "gfrp"):
        a = [x for x in amb if x["material"] == mat]
        q = np.quantile([x["mesafe"] for x in a], 0.25)
        near = [x for x in a if x["mesafe"] < q]
        summ["veri_belirsizligi"][mat] = {
            "aci_farki_medyan_deg": float(np.median([x["aci_farki_deg"] for x in a])),
            "iou_medyan": float(np.median([x["iou"] for x in a])),
            "en_yakin_%25_mesafe_esigi": float(q),
            "en_yakin_%25_aci_farki_medyan_deg": float(np.median([x["aci_farki_deg"] for x in near])),
            "en_yakin_%25_iou_medyan": float(np.median([x["iou"] for x in near]))}
    (OUT / "test_ozet.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
