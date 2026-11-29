# Sonuçlar (Gün 4–6)

Otomatik üretildi: `experiments/summarize.py`. Tüm sayılar keskin (ikili ρ, ayrık modda tek açı) tasarımın NN'siz saf FEA analizinden.

L-braket 100×100 mm (60×60 kesik), mesh 100×100, F = 100 N, N_max = 4, t_ply = 0.125 mm. M* = 0.2 × (CFRP ile tam dolu kütle) = aynı kütle iki malzemede.

## 1. Compliance-only (Gün 4), tohum duyarlılığı

| malzeme | mod | c tohum 0 | c tohum 1 | c tohum 2 | en iyi c [N·mm] | yayılım (max/min) |
|---|---|---|---|---|---|---|
| CFRP | sürekli θ | 61.09 | 52.33 | 66.5 | **52.33** | 1.27 |
| CFRP | ayrık (DMO) | 59.26 | 55.87 | 58.51 | **55.87** | 1.06 |
| CFRP | sabit 0° | 421.9 | 417.3 | 416.4 | **416.4** | 1.01 |
| CFRP | quasi-izotropik | 107.4 | — | — | **107.4** | 1.00 |
| GFRP | sürekli θ | 280.5 | 250.5 | 231.6 | **231.6** | 1.21 |
| GFRP | ayrık (DMO) | 255.2 | 254.8 | 263.3 | **254.8** | 1.03 |
| GFRP | sabit 0° | 789.3 | 748.9 | 744.9 | **744.9** | 1.06 |
| GFRP | quasi-izotropik | 459.1 | — | — | **459.1** | 1.00 |

## 2. Hipotez: fiber yönü optimizasyonunun kazancı

Oran c(referans)/c(sürekli θ), **tüm tohum çiftleri** üzerinden: min – medyan – max (3 × 3 çift; QI tek tohumlu → 3 çift). En iyi–en iyi oranı yalnızca bilgi için.

| malzeme | E1/E2 | sabit 0° | QI | ayrık θ |
|---|---|---|---|---|
| CFRP | 17.57 | 6.26 – **6.83** – 8.06 (en iyi/en iyi 7.96) | 1.61 – **1.76** – 2.05 (en iyi/en iyi 2.05) | 0.84 – **0.96** – 1.13 (en iyi/en iyi 1.07) |
| GFRP | 4.67 | 2.66 – **2.99** – 3.41 (en iyi/en iyi 3.22) | 1.64 – **1.83** – 1.98 (en iyi/en iyi 1.98) | 0.91 – **1.02** – 1.14 (en iyi/en iyi 1.10) |

## 3. Tsai-Wu (Gün 5–6)

Kısıt: SF·S ≤ 1, SF = 1.5, S = 1/R (güç oranı; S ≤ 1 ⇔ FI ≤ 1). Yük düğümlerine 3 mm'den yakın elemanlar hariç (ayrıca raporlanır). İç köşe bölgesi: (40, 40) çevresinde r < 10 mm.

| malzeme | mod | kısıt | c [N·mm] | M/M* | S_max | SF·S_max | FI_max | S iç köşe | kritik (x, y) | S (yük bölgesi dahil) | sağlandı? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GFRP | sürekli θ | yok (Gün 4, tohum 0) | 280.5 | ≈1 | 2.605 | 3.907 | 3.697 | 2.605 | (39.5, 39.5) | — | hayır |
| GFRP | sürekli θ | **Tsai-Wu** | 572.5 | 0.998 | 1.838 | 2.757 | 5.729 | 1.838 | (39.5, 39.5) | 1.957 | **HAYIR** |
| GFRP | ayrık (DMO) | yok (Gün 4, tohum 0) | 255.2 | ≈1 | 3.350 | 5.025 | 5.436 | 3.350 | (39.5, 39.5) | — | hayır |
| GFRP | ayrık (DMO) | **Tsai-Wu** | 4121 | 1.000 | 37.426 | 56.139 | 767.162 | 22.056 | (38.5, 56.5) | 37.426 | **HAYIR** |
| CFRP | sürekli θ | yok (Gün 4, tohum 0) | 61.09 | ≈1 | 1.048 | 1.572 | 1.058 | 0.937 | (48.5, 10.5) | — | hayır |
| CFRP | sürekli θ | **Tsai-Wu** | 73.7 | 0.994 | 0.658 | 0.986 | 0.611 | 0.654 | (68.5, 12.5) | 1.942 | **evet** |
| CFRP | ayrık (DMO) | yok (Gün 4, tohum 0) | 59.26 | ≈1 | 1.709 | 2.564 | 1.927 | 0.927 | (8.5, 26.5) | — | hayır |
| CFRP | ayrık (DMO) | **Tsai-Wu** | 462 | 0.999 | 9.020 | 13.530 | 29.112 | 9.020 | (40.5, 39.5) | 9.020 | **HAYIR** |

## 4. Notlar

- Yorumlar ve sınırlamalar docs/RAPOR.md'dedir; bu dosya yalnızca sayıları listeler.
- Tsai-Wu kısıtlı koşular tek tohumludur (tohum 0). 'Ayrık + Tsai-Wu' satırı tek aşamalı yöntemdir (hasar ölçüsü interpolasyonu, t_iters 200, lr çarpanı 1); iki aşamalı yöntem §6'da.
- S değerleri h = 1 mm mesh'te eleman merkezinde hesaplanır. İç köşe ve basamaklı sınırlar nedeniyle mesh inceldikçe büyürler (RAPOR §6, Şekil I); mesh'ten bağımsız değildir.
- Eşikleme (ρ > 0.5) kütleyi en fazla ~%1 değiştiriyor (M/M* sütunu).

## 5. Ayrık mod + Tsai-Wu denemeleri (Gün 7)

Her satır tek koşu (CFRP/GFRP, SF = 1.5, kütle projeksiyonu, kısıt it 150'de). Değişenler: DMO interpolasyonu (gerilme: S(Σwσ_i), hasar ölçüsü: Σw S(σ_i)), soğuma (t_iters, T_end), kısıt sonrası lr çarpanı, iterasyon sayısı (yakınsama ile erken durma: 'iterasyon' sütunu; erken duran koşuda kısıt GRİ tasarımda sağlanmıştı, açılar gri kaldığı için keskin tasarımda sağlanmıyor). §3'teki ayrık + Tsai-Wu koşusu bu tablodaki 'hasar ölçüsü, t_iters 200, lr 1' satırıyla aynı ayardır.

| malzeme | interpolasyon | t_iters | T_end | lr çarpanı | iterasyon | c [N·mm] | M/M* | S_max | SF·S_max | açı griliği (son) | sağlandı? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CFRP | gerilme | 300 | 0.05 | 1 | 500/500 | 350.9 | 1.000 | 5.795 | 8.692 | 0.0002 | **hayır** |
| CFRP | gerilme | 450 | 0.05 | 1 | 500/500 | 1.357e+07 | 1.000 | 5.585 | 8.377 | 0.0005 | **hayır** |
| CFRP | hasar ölçüsü | 200 | 0.05 | 1 | 500/500 | 462 | 0.999 | 9.020 | 13.530 | 0.0004 | **hayır** |
| CFRP | hasar ölçüsü | 450 | 0.05 | 1 | 500/500 | 223 | 0.998 | 2.178 | 3.267 | 0.0003 | **hayır** |
| CFRP | hasar ölçüsü | 450 | 0.005 | 0.1 | 500/500 | 79.16 | 1.002 | 0.765 | 1.148 | 0.0024 | **hayır** |
| CFRP | hasar ölçüsü | 450 | 0.005 | 0.1 | 700/700 | 110.6 | 0.996 | 1.090 | 1.636 | 0.0010 | **hayır** |
| CFRP | hasar ölçüsü | 450 | 0.005 | 0.1 | 1000/1000 | 142.3 | 0.999 | 2.633 | 3.949 | 0.0016 | **hayır** |
| CFRP | hasar ölçüsü | 200 | 0.05 | 0.1 | 296/500 | 58.23 | 1.002 | 1.424 | 2.135 | 0.0614 | **hayır** |
| CFRP | hasar ölçüsü | 450 | 0.05 | 0.1 | 500/500 | 70.61 | 0.998 | 1.212 | 1.818 | 0.0282 | **hayır** |
| GFRP | hasar ölçüsü | 450 | 0.005 | 0.1 | 1000/1000 | 432.8 | 0.998 | 1.792 | 2.689 | 0.0001 | **hayır** |

## 6. İki aşamalı ayrık Tsai-Wu: açılar dondurulmuş (Gün 7)

Aşama 1 = §5'teki n500 ayarı (hasar ölçüsü interpolasyonu, t_iters 450, T_end 0.005, lr × 0.1). Aşama 2: açılar aşama 1'in argmax'ında sabit, ağ aşama 1 ağırlıklarından başlar, yalnızca ρ_k optimize edilir; kısıt baştan tam devrede (λ, α devralınır), lr = 5e-4, en fazla 400 iterasyon. Sayılar keskin tasarımın NN'siz yeniden analizinden.

| malzeme | aşama | iterasyon | c [N·mm] | M/M* | S_max | SF·S_max | S_köşe | kritik (x, y) | sağlandı? |
|---|---|---|---|---|---|---|---|---|---|
| CFRP | 1 | 500 | 79.16 | 1.002 | 0.765 | 1.148 | 0.764 | (25.5, 42.5) | **hayır** |
| CFRP | 2 | 400 | 84.56 | 0.999 | 0.693 | 1.039 | 0.693 | (39.5, 40.5) | **hayır** |
| GFRP | 1 | 500 | 339.6 | 0.996 | 1.711 | 2.566 | 1.711 | (39.5, 39.5) | **hayır** |
| GFRP | 2 | 400 | 390.5 | 0.999 | 1.611 | 2.416 | 1.611 | (40.5, 38.5) | **hayır** |
