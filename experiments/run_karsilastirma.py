r"""NN'nin katkısını ölçen iki deney.

1) NN'siz referans (results/dogrudan/): eleman başına değişken + yoğunluk filtresi, aynı FEA/kütle/Adam.
     dogrudan <malzeme> <tohum> [r_mm] [lr]
2) Genelleme (results/genelleme/): yük açısına koşullu tek ağ, eğitimde görülmeyen açılarda test.
     bireysel <φ>     tek açı için ayrı NN koşusu (referans)
     kosullu [σ_φ]    koşullu ağı eğit (σ_φ: φ'yi Fourier fazına da kat), eğitim + test açılarında analiz et

Çalıştır: .venv\Scripts\python experiments\run_karsilastirma.py <komut> ...
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.conditional import evaluate, optimize_conditional
from cfao.config import ConditionalConfig, conditional_reference_config, direct_config
from cfao.postprocess import alignment_field
from run_lbracket import RESULTS, run_case


def dump(row, path: Path):
    path.write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def dogrudan(mat: str, seed: int, radius: float = 2.5, lr: float | None = None):
    out = RESULTS / "dogrudan"
    out.mkdir(parents=True, exist_ok=True)
    cfg = direct_config(mat, seed, radius) if lr is None else direct_config(mat, seed, radius, lr)
    tag = f"{mat}_r{radius:g}_lr{cfg.optim.lr:g}_seed{seed}"
    row = run_case(cfg, out, tag)
    row.update({"parametrizasyon": "dogrudan", "r_mm": radius, "lr": cfg.optim.lr, "seed": seed})
    dump(row, out / f"{tag}.json")


def bireysel(phi: float):
    out = RESULTS / "genelleme"
    out.mkdir(parents=True, exist_ok=True)
    cfg = conditional_reference_config(phi)
    tag = f"bireysel_phi{phi:g}"
    row = run_case(cfg, out, tag)
    row.update({"phi_deg": phi})
    dump(row, out / f"{tag}.json")


def kosullu(cond_sigma: float | None = None):
    out = RESULTS / "genelleme"
    out.mkdir(parents=True, exist_ok=True)
    cfg, cc = conditional_reference_config(0.0), ConditionalConfig(cond_sigma=cond_sigma)
    tag = "kosullu" if cond_sigma is None else f"kosullu_fourier{cond_sigma:g}"
    net, M_star, hist, sec = optimize_conditional(cfg, cc)
    rows, designs = [], {}
    for phi in sorted(cc.phi_train_deg + cc.phi_test_deg):
        rho_b, ang_b, c, u, ev = evaluate(net, cfg, cc, phi, M_star)
        d, w = alignment_field(ev, rho_b, u, ang_b)
        rows.append({"phi_deg": phi, "kume": "egitim" if phi in cc.phi_train_deg else "test", "c_keskin": c,
                     "M_keskin/M*": ev.mass(rho_b).item() / M_star,
                     "hizalanma_deg": float(np.degrees((w * d).sum().item() / w.sum().item()))})
        designs[phi] = {"rho_sharp": rho_b, "ang_sharp": ang_b}
        print(rows[-1], flush=True)
    torch.save({"net": net.state_dict(), "designs": designs, "history": asdict(hist), "M_star": M_star,
                "config": asdict(cfg), "conditional": asdict(cc), "sure_s": sec}, out / f"{tag}.pt")
    dump({"sure_s": sec, "iter": cc.n_iter, "satirlar": rows}, out / f"{tag}.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "dogrudan":
        dogrudan(a[0], int(a[1]), float(a[2]) if len(a) > 2 else 2.5, float(a[3]) if len(a) > 3 else None)
    elif cmd == "bireysel":
        bireysel(float(a[0]))
    elif cmd == "kosullu":
        kosullu(float(a[0]) if a else None)
