r"""Kayıtlı tüm keskin tasarımların Tsai-Wu değerlerini 2×2 Gauss noktalarında yeniden hesaplar.

Gün 5–7 koşuları gerilmeyi eleman merkezinde okudu; merkez, tek eleman inceliğindeki çubuklarda düzlem içi
eğilme gerilmesini görmez (RAPOR §3.5). Bu betik optimizasyonu YENİDEN KOŞMAZ; yalnızca kaydedilmiş keskin
tasarımları (*.pt) failure_report (varsayılan: Gauss) ile yeniden analiz eder ve özet JSON'lardaki gerilme
alanlarını günceller. Eski merkez değerleri "<alan>_merkez" adıyla korunur (bir kez; tekrar çalıştırmak güvenli).
Güncellenen: day6/ozet.json, day6/compliance_only_tsai_wu.json, day7_ayrik_tw/*.json, day7_dondurulmus/*.json
Sonra: summarize.py, export_csv.py, analiz.py, day7_figures.py
Çalıştır: .venv\Scripts\python experiments\gauss_yeniden_analiz.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfao.config import StressConfig  # noqa: E402
from cfao.failure import failure_report  # noqa: E402
from kayit import CORNER, R, load_run  # noqa: E402

FIELDS = ("S_max", "SF*S_max", "FI_max", "S_kose", "S_max_yuk_bolgesi_dahil", "kritik_x", "kritik_y")


def gauss_fields(pt: Path) -> dict:
    run = load_run(pt)
    st = StressConfig()
    fr, _ = failure_report(run.ev, run.rho, run.ang, run.u, CORNER, st.corner_radius, st.exclude_load_radius)
    return {"S_max": fr["S_max"], "SF*S_max": run.sf * fr["S_max"], "FI_max": fr["FI_max"], "S_kose": fr["S_max_kose"],
            "S_max_yuk_bolgesi_dahil": fr["S_max_tum"], "kritik_x": fr["kritik_xy"][0], "kritik_y": fr["kritik_xy"][1]}


def update(row: dict, pt: Path) -> dict:
    new = gauss_fields(pt)
    for k in FIELDS:
        if k in row and f"{k}_merkez" not in row:
            row[f"{k}_merkez"] = row[k]
        if k in row or k in ("S_max", "SF*S_max"):
            row[k] = new[k]
    row["gerilme_noktasi"] = "gauss"
    if "kisit_saglandi" in row:
        row["kisit_saglandi"] = bool(row["SF*S_max"] <= 1.0)
    return row


def rewrite(path: Path, pt_of):
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d if isinstance(d, list) else [d]
    for r in rows:
        pt = pt_of(r)
        if pt is not None and pt.exists():
            update(r, pt)
            print(f"{path.parent.name}/{path.name}: {pt.name}  SF·S merkez {r.get('SF*S_max_merkez', float('nan')):.3f}"
                  f" → Gauss {r['SF*S_max']:.3f}", flush=True)
    path.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rewrite(R / "day6" / "ozet.json", lambda r: R / "day6" / f"{r['malzeme']}_{r['mod']}_tsaiwu.pt")
    rewrite(R / "day6" / "compliance_only_tsai_wu.json",
            lambda r: None if r["mod"] == "qi" else R / "day4" / f"{r['malzeme']}_{r['mod']}.pt")
    for js in sorted((R / "day7_ayrik_tw").glob("*.json")):
        rewrite(js, lambda r, js=js: js.with_suffix(".pt"))
    for mat in ("cfrp", "gfrp"):
        rewrite(R / "day7_dondurulmus" / f"{mat}.json",
                lambda r, mat=mat: R / "day7_dondurulmus" / f"{mat}_asama{r['asama']}.pt")
