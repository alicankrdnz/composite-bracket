# Kompozit L-Braket için Eşzamanlı Topoloji ve Fiber Açısı Optimizasyonu (CFAO)

Kompozit (CFRP T300/5208 ve GFRP E-cam/epoksi) bir L-braket için, sabit kütlede rijitliği
maksimize eden (compliance minimizasyonu) eşzamanlı topoloji + fiber açısı optimizasyonu.
Değişken katman sayısı ve Tsai-Wu kırılma kısıtı (P-norm, qp-relaxation) da modelde yer alıyor.

- **FEA kendi kodumuz:** Q4 ortotropik membran elemanı, PyTorch (float64) içinde
  diferansiyellenebilir. Lineer çözüm, adjoint'i elle yazılmış bir `torch.autograd.Function`.
  Ticari çözücü yok.
- **ML:** tasarım alanları (katman varlığı ρ_k, fiber açısı θ_k) Fourier özellikli bir sinir
  ağının çıktısıdır (TOuNN tarzı). Optimize edilen şey ağ ağırlıklarıdır.
- **Açı modları:** sürekli (cos 2θ, sin 2θ) ve ayrık (DMO, softmax; 0/±45/90°).
- **Raporlanan sayılar** keskinleştirilmiş (ikili) tasarımın NN'siz, saf FEA ile yeniden
  analizinden gelir; gri tasarımdan değil.

Ayrıntılı rapor: **[docs/RAPOR.md](docs/RAPOR.md)** · Tüm sonuç tabloları:
[docs/SONUCLAR.md](docs/SONUCLAR.md) · Matematiksel formülasyon: [docs/SPEC.md](docs/SPEC.md)

**İkinci çalışma, kendi FEA verimizle makine öğrenmesi:** [docs/ML_RAPOR.md](docs/ML_RAPOR.md). 1000 FEA optimumu
üzerinde eğitilen ağ, (yük açısı, kütle, malzeme) → optimum tasarım tahmini yapıyor; CFRP–GFRP karşılaştırması içeriyor.

## Kurulum

Python 3.14.6 ile test edildi (Windows, CPU).

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Linux/macOS'ta `.venv\Scripts\python` yerine `.venv/bin/python` kullanın.

## Doğrulama (testler)

```
.venv\Scripts\python -m pytest
```

Tüm testler yaklaşık 20 saniyede çalışır. Kapsamı:
- rijit cisim modları ve patch testi,
- konsol kirişte Timoshenko çözümüne yakınsama,
- tüm gradyanlar için `torch.autograd.gradcheck`,
- kayıtlı sonuç dosyalarının config'lerinin `cfao/config.py`'deki hazır ayarlarla aynı olduğu.

Ayrıntılı liste için bkz. RAPOR §4.

## Sonuçları yeniden üretme

```
.venv\Scripts\python experiments\day1_verification.py     # konsol kiriş yakınsaması
.venv\Scripts\python experiments\day2_adjoint_check.py    # Taylor kalan testi (adjoint)
.venv\Scripts\python experiments\day3_benchmarks.py       # konsol / MBB
.venv\Scripts\python experiments\run_lbracket.py day4     # compliance-only, 8 koşu
.venv\Scripts\python experiments\run_lbracket.py day6     # Tsai-Wu kısıtlı + tohum koşuları
.venv\Scripts\python experiments\run_lbracket.py day7_frozen cfrp   # iki aşamalı ayrık Tsai-Wu
.venv\Scripts\python experiments\run_lbracket.py sigma 2 0          # Fourier σ ablasyonu (σ, tohum)
.venv\Scripts\python experiments\summarize.py             # docs/SONUCLAR.md
.venv\Scripts\python experiments\day7_figures.py          # Şekil 1, 4, 6
.venv\Scripts\python experiments\analiz.py                # ML/topoloji analizi, Şekil A–I
.venv\Scripts\python experiments\export_csv.py            # tüm çıktılar CSV olarak
.venv\Scripts\python experiments\run_karsilastirma.py dogrudan cfrp 0   # NN'siz klasik referans
.venv\Scripts\python experiments\run_karsilastirma.py kosullu 0.25      # yük açısına koşullu ağ (genelleme)
.venv\Scripts\python experiments\analiz_karsilastirma.py  # Şekil J (NN vs klasik), K (genelleme)
.venv\Scripts\python experiments\linkedin_yeni.py         # yeni deneylerin paylaşım görselleri
.venv\Scripts\python experiments\linkedin_gorsel.py       # tek sayfalık özet görsel
.venv\Scripts\python experiments\linkedin_metinsiz.py     # tasarım görseli, rijitlik ve öğrenme grafikleri: metinsiz + eksenli (*_eksenli), değerleri CSV
.venv\Scripts\python experiments\reproduce_check.py <dizin>   # bit düzeyinde tekrar üretim kontrolü
```

Koşular deterministiktir (sabit tohum, float64, CPU). Her L-braket koşusu tek çekirdekte
birkaç dakika sürer.

## Dizin yapısı

```
cfao/
  config.py        tüm fiziksel/sayısal parametreler ve raporlanan koşuların hazır ayarları
  materials.py     malzeme verisi (Kaw), Q̄, Tsai-Pagano invaryantları, Tsai-Wu katsayıları
  mesh.py          yapısal Q4 grid, L-braket pasif bölgesi, sınır koşulları, yük
  element.py       Q4 ortotropik düzlem gerilme eleman rijitliği (vektörize)
  fea.py           montaj, sınır koşulları, adjoint'li lineer çözüm (autograd.Function)
  laminate.py      katman bazlı SIMP, membran rijitliği A, kütle
  network.py       Fourier özellikli MLP; ρ_k (kümülatif sigmoid), açı başlıkları, isteğe bağlı yük açısı girdisi
  direct.py        NN'siz klasik referans: eleman başına değişken + yoğunluk filtresi
  conditional.py   yük açısına koşullu tek ağ: eğitim ve görülmemiş açılarda değerlendirme
  failure.py       katman gerilmeleri, Tsai-Wu güç oranı, qp-relaxation, P-norm kısıtı
  optimize.py      kayıp, kütle kısıtı (AL / projeksiyon), continuation çizelgeleri
  postprocess.py   keskinleştirme, NN'siz yeniden analiz, grafikler
  benchmarks.py    konsol / MBB kıyas problemleri (Gün 3)
tests/             pytest testleri (modül başına)
experiments/       koşu ve şekil scriptleri
  kayit.py         kayıtlı koşuyu (.pt) okuyup NN'siz yeniden analiz eden ortak yardımcı
  results/         tüm çıktılar: tasarım görselleri (.png), geçmiş grafikleri, özet tablolar
                   (.csv/.json) ve tam sonuç dosyaları (.pt: ρ, açılar, geçmiş, config)
    analiz/        birleşik karşılaştırma ve ML/topoloji analizi şekilleri + analiz.json
    csv/           her koşu için eleman bazında tasarım alanları ve iterasyon geçmişi (CSV)
    linkedin/      tek sayfalık özet görsel
docs/              rapor, sonuç tabloları, formülasyon
```

Birimler: mm, N, MPa.

## Özet sonuçlar

![Tüm karşılaştırmalar](experiments/results/analiz/A_tum_karsilastirmalar.png)

Ayrıntılar ve sınırlamalar RAPOR'dadır; başarısız durumlar da raporlanmıştır.

- **Fiber yönü optimizasyonunun kazancı (aynı kütle, 3 × 3 tohum çifti):**
  - sabit 0° laminata göre: CFRP'de 6.3–8.1×, GFRP'de 2.7–3.4× (E1/E2: 17.6 ve 4.7);
  - quasi-izotropik laminata göre: iki malzemede de ≈ 1.8×.
  - Hipotez yalnızca sabit 0° referansıyla doğrulanıyor (RAPOR §5.3).
- **Fiziksel geçerlilik:** sinir ağının öğrendiği fiber alanı, asal gerilme yönüne ortalama
  0.5–0.6° içinde hizalı. Ağa bu bilgi verilmedi; compliance optimalite koşulu kendiliğinden ortaya çıktı.
- **Tsai-Wu kısıtı (SF = 1.5):** gerilme 2×2 Gauss noktalarında okunduğunda yalnızca CFRP + sürekli açıda, kısıt da Gauss'ta okunarak, h = 1 mm mesh'te sağlandı (bedel %68). İlk sürümdeki merkez okumalı "sağlandı (bedel %21)" sonucu geçersiz (RAPOR §3.5, §5.4).
  İç köşe tekilliği nedeniyle bu sonuç mesh'ten bağımsız değildir (RAPOR §7.1). GFRP ve ayrık modda sağlanamadı.
- **ML ablasyonu:** Fourier ölçeği σ filtre yarıçapı gibi davranıyor; varsayılan σ = 4 yerine
  σ = 1–2 ile c medyanı %18–20 daha düşük (RAPOR §6.6).
- **NN'siz klasik referans:** aynı FEA ve optimizer ile klasik yöntem daha rijit (medyan c CFRP'de %25,
  GFRP'de %10 düşük) ve tohuma çok daha az duyarlı; NN'nin fiber alanı ~%40 daha düzgün (RAPOR §6.7).
- **Genelleme:** yük açısına koşullu tek ağ, eğitimde görmediği açılarda ayrı optimizasyondan %0–18
  geride tasarım üretiyor (< 1 s); basit sürüm eksik öğrendi, yüksek frekanslı sürüm ezberledi (RAPOR §6.8).
- **Veri güdümlü model (ML_RAPOR):** MSE ile eğitilen ağ compliance'ı malzeme başına R² = 0.99+ ile tahmin ediyor, ama
  tasarımları en yakın komşudan kötü (veride çok-modlu optimumlar). Diferansiyellenebilir FEA ile fizik
  kayıplı ince ayardan sonra görülmemiş test problemlerinde medyan c / c_optimum GFRP'de 0.961, CFRP'de 0.988
  (CFRP'de kazanç yalnız düşük kütlede; ML_RAPOR §7.2); sonuç
  200×200 mesh'te de korunuyor.

## Kaynak

Malzeme verileri: A. K. Kaw, *Mechanics of Composite Materials*, 2. baskı, CRC Press, 2006.
Diğer kaynaklar RAPOR'un sonundadır.
