r"""Tekrarlanabilirlik kontrolü: Gün 4 koşularını ŞİMDİKİ kod + config.compliance_only_config
ile yeniden üretir ve kayıtlı keskin compliance ile karşılaştırır.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfao.config import compliance_only_config
from run_lbracket import RESULTS, run_case

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    old = {(r["malzeme"], r["mod"]): r["c_keskin"]
           for r in json.loads((RESULTS / "day4" / "ozet.json").read_text(encoding="utf-8"))}
    rows = []
    for mat, mode in (("cfrp", "continuous"), ("gfrp", "discrete")):
        row = run_case(compliance_only_config(mat, mode), out, f"{mat}_{mode}")
        rel = abs(row["c_keskin"] - old[(mat, mode)]) / old[(mat, mode)]
        rows.append({"malzeme": mat, "mod": mode, "c_kayitli": old[(mat, mode)],
                     "c_simdi": row["c_keskin"], "goreli_fark": rel})
        print(rows[-1], flush=True)
    (RESULTS / "day7_tekrar_uretim.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
