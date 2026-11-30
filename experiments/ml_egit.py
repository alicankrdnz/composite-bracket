r"""Veri güdümlü modeli (MLP veya CNN) FEA veri setiyle eğitir → experiments/results/ml/<model>.pt

Bölme %80/10/10 (SurrogateConfig.split_seed ile sabit). Test kümesi eğitim ve model seçiminde hiç kullanılmaz;
erken durdurma yalnızca doğrulama kümesine bakar.
Çalıştır: .venv\Scripts\python experiments\ml_egit.py cnn|mlp [iş parçacığı]
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import SurrogateConfig  # noqa: E402
from cfao.surrogate import CNNSurrogate, MLPSurrogate, load_dataset, split_indices, train  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "ml"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    kind = sys.argv[1]
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = SurrogateConfig()
    ds = load_dataset(ROOT / "veri")
    tr, va, te = split_indices(len(ds.u), cfg)
    torch.manual_seed(cfg.seed)
    model = CNNSurrogate(ds.passive, cfg.cnn_channels) if kind == "cnn" else MLPSurrogate(ds.passive, cfg.mlp_hidden)
    t0 = time.perf_counter()
    hist, stats = train(model, ds, tr, va, cfg, verbose=True)
    sec = time.perf_counter() - t0
    torch.save({"state": model.state_dict(), "logc_stats": stats, "kind": kind}, OUT / f"{kind}.pt")
    best = min(range(len(hist["dogrulama"])), key=hist["dogrulama"].__getitem__)
    info = {"model": kind, "parametre_sayisi": sum(p.numel() for p in model.parameters()),
            "epoch": len(hist["egitim"]), "en_iyi_epoch": best, "egitim_suresi_s": round(sec, 1),
            "n_egitim": len(tr), "n_dogrulama": len(va), "n_test": len(te), **hist}
    (OUT / f"{kind}_gecmis.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print(f"bitti: {kind}, {info['epoch']} epoch, en iyi {best}, {sec / 60:.1f} dk", flush=True)
