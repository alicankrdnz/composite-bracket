r"""Tsai-Wu kısıtlı sürekli-açı koşusu, kısıt gerilmesi 2×2 Gauss noktalarında → results/tsaiwu_gauss/

Gün 6 koşuları (results/day6/*_tsaiwu.pt) kısıtı eleman merkezinde okudu. Merkez, tek eleman inceliğindeki
çubuklarda düzlem içi eğilme gerilmesini görmez; Gauss okumasıyla yeniden analizde CFRP koşusu SF·S = 0.986'dan
1.459'a çıktı. Bu betik aynı ayarlarla, yalnızca StressConfig.points = "gauss" ile yeniden optimize eder.
Raporlanan S (failure_report) her durumda Gauss noktalarının en büyüğüdür.
Çalıştır: .venv\Scripts\python experiments\run_tsaiwu_gauss.py cfrp|gfrp
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import tsai_wu_config  # noqa: E402
from cfao.failure import TsaiWuConstraint  # noqa: E402
from run_lbracket import RESULTS, run_case, stress_post  # noqa: E402

OUT = RESULTS / "tsaiwu_gauss"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    mat = sys.argv[1]
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = tsai_wu_config(mat, "continuous")
    cfg.stress.points = "gauss"
    tw = TsaiWuConstraint.from_config(cfg.material, cfg.stress, cfg.optim.al_every)
    row = run_case(cfg, OUT, f"{mat}_continuous_tsaiwu_gauss", extra_loss=tw, post=stress_post(cfg))
    (OUT / f"{mat}_ozet.json").write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
