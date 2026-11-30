r"""FEA ile optimum tasarım veri seti üretimi → experiments/results/veri/

Her örnek: rastgele (φ, kütle oranı, malzeme) → klasik topoloji + fiber açısı optimizasyonu (50×50) →
  ornek_XXXX.npz: rho (ne, 4) gri, rho_keskin (ne, 4), c, s (ne, 4) = cos 2θ, sin 2θ, c_keskin, parametreler.
Kaldığı yerden devam eder (var olan örnekler atlanır).
Çalıştır: .venv\Scripts\python experiments\veri_uret.py <başlangıç> <bitiş> [işçi sayısı]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path(__file__).resolve().parent / "results" / "veri"


def make_sample(index: int) -> dict:
    import torch
    torch.set_num_threads(1)
    from cfao.config import DatasetConfig, dataset_sample
    from cfao.mesh import make_lbracket
    from cfao.optimize import optimize
    from cfao.postprocess import reanalyze
    path = OUT / f"ornek_{index:04d}.npz"
    if path.exists():
        return {"index": index, "atlandi": True}
    params, cfg = dataset_sample(DatasetConfig(), index)
    t0 = time.perf_counter()
    res = optimize(make_lbracket(cfg.geometry), cfg.material, cfg.laminate, cfg.network, cfg.optim, verbose=False)
    rep = reanalyze(res)
    sec = time.perf_counter() - t0
    np.savez_compressed(path, rho=res.rho.numpy(), rho_keskin=rep.rho_sharp.numpy(),
                        c=res.ang["c"].detach().numpy(), s=res.ang["s"].detach().numpy(),
                        c_gri=rep.compliance_gray, c_keskin=rep.compliance_sharp, M_yildiz=rep.target_mass,
                        M_keskin=rep.mass_sharp, phi_deg=params["phi_deg"], mass_fraction=params["mass_fraction"],
                        material=params["material"], sure_s=sec, iter=res.iterations)
    return {"index": index, **params, "c_keskin": rep.compliance_sharp, "sure_s": round(sec, 1)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(make_sample, i) for i in range(a, b)]
        for f in as_completed(futs):
            print(json.dumps(f.result(), ensure_ascii=False), flush=True)
