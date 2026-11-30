r"""MSE ile eğitilmiş modele fizik kayıplı (FEA-içi) ince ayar → experiments/results/ml/<model>_fizik.pt

Başlangıç: ml_egit.py çıktısı (<model>.pt). Aynı eğitim/doğrulama/test bölmesi; test kümesi yine kullanılmaz.
Çalıştır: .venv\Scripts\python experiments\ml_fizik.py cnn|mlp [iş parçacığı]
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import DatasetConfig, PhysicsTuneConfig, SurrogateConfig  # noqa: E402
from cfao.surrogate import load_dataset, physics_finetune, split_indices  # noqa: E402
from ml_degerlendir import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "ml"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    kind = sys.argv[1]
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    dc, sc, pc = DatasetConfig(), SurrogateConfig(), PhysicsTuneConfig()
    ds = load_dataset(ROOT / "veri", dc)
    tr, va, _ = split_indices(len(ds.u), sc)
    model, stats = load_model(kind, ds.passive, sc)
    t0 = time.perf_counter()
    hist = physics_finetune(model, ds, tr, va, pc, sc, stats, dc, verbose=True)
    sec = time.perf_counter() - t0
    torch.save({"state": model.state_dict(), "logc_stats": stats, "kind": kind}, OUT / f"{kind}_fizik.pt")
    info = {"model": kind, "epoch": len(hist["fizik"]), "sure_s": round(sec, 1),
            "en_iyi_dogrulama_medyan": min(hist["dogrulama_medyan"]), **hist}
    (OUT / f"{kind}_fizik_gecmis.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print(f"bitti: {kind}, {info['epoch']} epoch, {sec / 60:.1f} dk", flush=True)
