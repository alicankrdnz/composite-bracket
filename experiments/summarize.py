"""Gün 4–6 sonuç dosyalarından rapor tablolarını üretir → docs/SONUCLAR.md"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cfao.config import MATERIALS, ProjectConfig

R = ROOT / "experiments" / "results"
MODE_TR = {"continuous": "sürekli θ", "discrete": "ayrık (DMO)", "fixed0": "sabit 0°", "qi": "quasi-izotropik"}


def load(p):
    return json.loads((R / p).read_text(encoding="utf-8")) if (R / p).exists() else []


def ayrik_tw_table():
    """Gün 7: ayrık mod + Tsai-Wu denemeleri (results/day7_ayrik_tw/*.json, dosya adı = ayarlar)."""
    import re
    rows = []
    for f in sorted((R / "day7_ayrik_tw").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        m = re.match(r"(\w+?)_discrete_tsaiwu_t(\d+)_n(\d+)_(stres|index)(?:_lr([\d.]+))?(?:_T([\d.]+))?", f.stem)
        mat, t_it, n_it, interp, lr, t_end = m.groups()
        rows.append((mat, {"stres": "gerilme", "index": "hasar ölçüsü"}[interp], int(t_it), float(t_end or 0.05),
                     float(lr or 1.0), int(n_it), r))
    if not rows:
        return []
    rows.sort(key=lambda x: (x[0], x[1] != "gerilme", -x[4], x[3], x[5], x[2]))
    L = ["", "## 5. Ayrık mod + Tsai-Wu denemeleri (Gün 7)", "",
         "Her satır tek koşu (CFRP/GFRP, SF = 1.5, kütle projeksiyonu, kısıt it 150'de). Değişenler: "
         "DMO interpolasyonu (gerilme: S(Σwσ_i), hasar ölçüsü: Σw S(σ_i)), soğuma (t_iters, T_end), kısıt "
         "sonrası lr çarpanı, iterasyon sayısı (yakınsama ile erken durma: 'iterasyon' sütunu; erken duran koşuda kısıt GRİ tasarımda sağlanmıştı, açılar gri kaldığı için keskin tasarımda sağlanmıyor). §3'teki ayrık + Tsai-Wu koşusu bu tablodaki 'hasar ölçüsü, t_iters 200, lr 1' satırıyla aynı ayardır.", "",
         "| malzeme | interpolasyon | t_iters | T_end | lr çarpanı | iterasyon | c [N·mm] | M/M* | S_max | SF·S_max | "
         "açı griliği (son) | sağlandı? |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mat, interp, t_it, t_end, lr, n_it, r in rows:
        L.append(f"| {mat.upper()} | {interp} | {t_it} | {t_end:g} | {lr:g} | {r['iter']}/{n_it} | {r['c_keskin']:.4g} | "
                 f"{r['M_keskin/M*']:.3f} | {r['S_max']:.3f} | {r['SF*S_max']:.3f} | {r['aci_grilik']:.4f} | "
                 f"**{'evet' if r['kisit_saglandi'] else 'hayır'}** |")
    return L


def dondurulmus_table():
    """Gün 7: iki aşamalı ayrık Tsai-Wu (results/day7_dondurulmus/<malzeme>.json)."""
    rows = [(m, r) for m in ("cfrp", "gfrp") for r in load(f"day7_dondurulmus/{m}.json")]
    if not rows:
        return []
    L = ["", "## 6. İki aşamalı ayrık Tsai-Wu: açılar dondurulmuş (Gün 7)", "",
         "Aşama 1 = §5'teki n500 ayarı (hasar ölçüsü interpolasyonu, t_iters 450, T_end 0.005, lr × 0.1). "
         "Aşama 2: açılar aşama 1'in argmax'ında sabit, ağ aşama 1 ağırlıklarından başlar, yalnızca ρ_k "
         "optimize edilir; kısıt baştan tam devrede (λ, α devralınır), lr = 5e-4, en fazla 400 iterasyon. "
         "Sayılar keskin tasarımın NN'siz yeniden analizinden.", "",
         "| malzeme | aşama | iterasyon | c [N·mm] | M/M* | S_max | SF·S_max | S_köşe | kritik (x, y) | sağlandı? |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in rows:
        L.append(f"| {m.upper()} | {r['asama']} | {r['iter']} | {r['c_keskin']:.4g} | {r['M_keskin/M*']:.3f} | "
                 f"{r['S_max']:.3f} | {r['SF*S_max']:.3f} | {r['S_kose']:.3f} | ({r['kritik_x']:g}, {r['kritik_y']:g}) | "
                 f"**{'evet' if r['kisit_saglandi'] else 'hayır'}** |")
    return L


def gauss_table():
    """Kısıtın da 2×2 Gauss noktalarında okunduğu yeniden koşular (run_tsaiwu_gauss.py)."""
    rows = [load(f"tsaiwu_gauss/{m}_ozet.json") for m in MATERIALS
            if (R / "tsaiwu_gauss" / f"{m}_ozet.json").exists()]
    if not rows:
        return []
    L = ["", "## 7. Tsai-Wu, kısıt Gauss noktalarında (sürekli θ)", "",
         "Aynı ayarlar (§3), yalnızca `StressConfig.points = \"gauss\"`: kısıt P-normu her elemanın dört Gauss "
         "noktasındaki S'yi içerir. Tek tohum.", "",
         "| malzeme | iterasyon | c [N·mm] | M/M* | S_max | SF·S_max | S iç köşe | kritik (x, y) | sağlandı? |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['malzeme'].upper()} | {r['iter']} | {r['c_keskin']:.4g} | {r['M_keskin/M*']:.3f} | "
                 f"{r['S_max']:.3f} | {r['SF*S_max']:.3f} | {r['S_kose']:.3f} | ({r['kritik_x']:g}, {r['kritik_y']:g}) | "
                 f"**{'evet' if r['SF*S_max'] <= 1 else 'hayır'}** |")
    return L


def main():
    cfg = ProjectConfig()
    day4 = load("day4/ozet.json")
    seeds = load("day6/tohumlar.json")
    before = {(r["malzeme"], r["mod"]): r for r in load("day6/compliance_only_tsai_wu.json")}
    tw = load("day6/ozet.json")

    cs = {}
    for r in day4:
        cs.setdefault((r["malzeme"], r["mod"]), {})[0] = r["c_keskin"]
    for r in seeds:
        cs.setdefault((r["malzeme"], r["mod"]), {})[r["seed"]] = r["c_keskin"]

    L = ["# Sonuçlar (Gün 4–6)", "",
         "Otomatik üretildi: `experiments/summarize.py`. Tüm sayılar keskin (ikili ρ, ayrık modda tek açı) "
         "tasarımın NN'siz saf FEA analizinden.", "",
         f"L-braket 100×100 mm (60×60 kesik), mesh {cfg.geometry.nelx}×{cfg.geometry.nely}, "
         f"F = {cfg.geometry.load_total:g} N, N_max = {cfg.laminate.n_max}, t_ply = {cfg.laminate.t_ply} mm. "
         f"M* = {cfg.optim.mass_fraction} × (CFRP ile tam dolu kütle) = aynı kütle iki malzemede.", "",
         "## 1. Compliance-only (Gün 4), tohum duyarlılığı", "",
         "| malzeme | mod | c tohum 0 | c tohum 1 | c tohum 2 | en iyi c [N·mm] | yayılım (max/min) |",
         "|---|---|---|---|---|---|---|"]
    best = {}
    for m in MATERIALS:
        for mode in MODE_TR:
            d = cs.get((m, mode))
            if not d:
                continue
            vals = [d.get(s) for s in (0, 1, 2)]
            got = [v for v in vals if v is not None]
            best[(m, mode)] = min(got)
            cells = [f"{v:.4g}" if v is not None else "—" for v in vals]
            L.append(f"| {m.upper()} | {MODE_TR[mode]} | " + " | ".join(cells)
                     + f" | **{min(got):.4g}** | {max(got) / min(got):.2f} |")

    L += ["", "## 2. Hipotez: fiber yönü optimizasyonunun kazancı", "",
          "Oran c(referans)/c(sürekli θ), **tüm tohum çiftleri** üzerinden: min – medyan – max "
          "(3 × 3 çift; QI tek tohumlu → 3 çift). En iyi–en iyi oranı yalnızca bilgi için.", "",
          "| malzeme | E1/E2 | sabit 0° | QI | ayrık θ |", "|---|---|---|---|---|"]
    for m, mat in MATERIALS.items():
        cells = []
        for ref in ("fixed0", "qi", "discrete"):
            r = np.array([b / a for a in cs[(m, "continuous")].values() for b in cs[(m, ref)].values()])
            cells.append(f"{r.min():.2f} – **{np.median(r):.2f}** – {r.max():.2f} "
                         f"(en iyi/en iyi {best[(m, ref)] / best[(m, 'continuous')]:.2f})")
        L.append(f"| {m.upper()} | {mat.E1 / mat.E2:.2f} | " + " | ".join(cells) + " |")

    L += ["", "## 3. Tsai-Wu (Gün 5–6)", "",
          f"Kısıt: SF·S ≤ 1, SF = {cfg.stress.safety_factor}, S = 1/R (güç oranı; S ≤ 1 ⇔ FI ≤ 1). "
          f"Yük düğümlerine {cfg.stress.exclude_load_radius:g} mm'den yakın elemanlar hariç (ayrıca raporlanır). "
          f"İç köşe bölgesi: (40, 40) çevresinde r < {cfg.stress.corner_radius:g} mm.", "",
          "| malzeme | mod | kısıt | c [N·mm] | M/M* | S_max | SF·S_max | SF·S (merkez, eski) | FI_max | S iç köşe | kritik (x, y) | S (yük bölgesi dahil) | sağlandı? |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in tw:
        key = (r["malzeme"], r["mod"])
        if key in before:
            o = before[key]
            L.append(f"| {r['malzeme'].upper()} | {MODE_TR[r['mod']]} | yok (Gün 4, tohum 0) | {o['c_keskin']:.4g} | ≈1 | "
                     f"{o['S_max']:.3f} | {o['SF*S_max']:.3f} | {o.get('SF*S_max_merkez', float('nan')):.3f} | "
                     f"{o['FI_max']:.3f} | {o['S_kose']:.3f} | "
                     f"({o['kritik_x']:g}, {o['kritik_y']:g}) | — | {'evet' if o['SF*S_max'] <= 1 else 'hayır'} |")
        L.append(f"| {r['malzeme'].upper()} | {MODE_TR[r['mod']]} | **Tsai-Wu** | {r['c_keskin']:.4g} | {r['M_keskin/M*']:.3f} | "
                 f"{r['S_max']:.3f} | {r['SF*S_max']:.3f} | {r.get('SF*S_max_merkez', float('nan')):.3f} | "
                 f"{r['FI_max']:.3f} | {r['S_kose']:.3f} | "
                 f"({r['kritik_x']:g}, {r['kritik_y']:g}) | {r['S_max_yuk_bolgesi_dahil']:.3f} | "
                 f"**{'evet' if r['kisit_saglandi'] else 'HAYIR'}** |")
    L += ["", "## 4. Notlar", "",
          "- Yorumlar ve sınırlamalar docs/RAPOR.md'dedir; bu dosya yalnızca sayıları listeler.",
          "- Tsai-Wu kısıtlı koşular tek tohumludur (tohum 0). 'Ayrık + Tsai-Wu' satırı tek aşamalı yöntemdir "
          "(hasar ölçüsü interpolasyonu, t_iters 200, lr çarpanı 1); iki aşamalı yöntem §6'da.",
          "- S değerleri h = 1 mm mesh'te, 2×2 Gauss noktalarının en büyüğüdür (gauss_yeniden_analiz.py). "
          "Bu bölümdeki koşular optimizasyon sırasında kısıtı eleman merkezinde okudu; merkez, tek eleman "
          "inceliğindeki çubuklarda eğilme gerilmesini görmez. Eski merkez değerleri ayrı sütunda. Kısıtın da "
          "Gauss noktalarında okunduğu yeniden koşular §7'de.",
          "- İç köşe ve basamaklı sınırlar nedeniyle S mesh inceldikçe büyür (RAPOR §7.1, Şekil I); "
          "mesh'ten bağımsız değildir.",
          "- Eşikleme (ρ > 0.5) kütleyi en fazla ~%1 değiştiriyor (M/M* sütunu)."]
    L += ayrik_tw_table()
    L += dondurulmus_table()
    L += gauss_table()
    (ROOT / "docs" / "SONUCLAR.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
