r"""Eğitim–test kütle eşleme tutarlılığı → experiments/results/ml/kutle_esleme.json

Fizik ince ayarında ağın ρ'su logit kaydırmasıyla (mass_projection) kütleye eşlenir; test protokolü ise gri ρ'yu
eşikler (mass_matched). Çok katmanlı elemanlarda bu ikisi aynı sıralamayı vermeyebilir. Bu betik fizik ayarlı
CNN'in test tasarımlarını iki yolla ikiler ve saf FEA c / c_opt'u karşılaştırır:
  A) test protokolü: gri ρ → kütle eşlemeli eşik (raporlanan)
  B) eğitimle tutarlı: logit → mass_projection (M = M*) → kütle eşlemeli eşik
Çalıştır: .venv\Scripts\python experiments\ml_kutle_esleme.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import DatasetConfig, SurrogateConfig  # noqa: E402
from cfao.optimize import mass_projection  # noqa: E402
from cfao.surrogate import fea_check, load_dataset, sample_evaluator, split_indices, to_elements  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(4)
    dc, sc = DatasetConfig(), SurrogateConfig()
    ds = load_dataset(ROOT / "veri", dc)
    _, _, te = split_indices(len(ds.u), sc)
    model, _ = load_model("cnn_fizik", ds.passive, sc)
    rows = []
    for i in te:
        ev, M = sample_evaluator(dc, ds.meta[i]["index"])
        c_ref = fea_check(ev, M, to_elements(ds.rho[i]), to_elements(ds.cs[i]))[0]
        with torch.no_grad():
            rho, cs, _ = model(ds.u[i:i + 1])
            logits = to_elements(model.last_logits[0])
        rho_p, _ = mass_projection(logits, ev, M)  # η türevi için autograd açık olmalı
        cs_el = to_elements(cs[0])
        rows.append({"material": ds.meta[i]["material"],
                     "A_test_protokolu": fea_check(ev, M, to_elements(rho[0]), cs_el)[0] / c_ref,
                     "B_egitimle_tutarli": fea_check(ev, M, rho_p.detach(), cs_el)[0] / c_ref})
    out = {}
    for mat in ("cfrp", "gfrp", "hepsi"):
        r = [x for x in rows if mat == "hepsi" or x["material"] == mat]
        a = np.array([x["A_test_protokolu"] for x in r])
        b = np.array([x["B_egitimle_tutarli"] for x in r])
        out[mat] = {"n": len(r), "A_medyan": float(np.median(a)), "B_medyan": float(np.median(b)),
                    "B/A_medyan": float(np.median(b / a)), "B/A_min": float((b / a).min()),
                    "B/A_maks": float((b / a).max())}
    (ROOT / "ml" / "kutle_esleme.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
