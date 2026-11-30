# Kompozit L-Braket için Eşzamanlı Topoloji ve Fiber Açısı Optimizasyonu (CFAO)

*CFRP (T300/5208) ve GFRP (E-cam/epoksi) karşılaştırması, değişken katman sayısı, Tsai-Wu kısıtı, sinir ağı ile yeniden parametrizasyon*

Tablolardaki tüm sayılar, keskinleştirilmiş (ikili ρ, ayrık modda tek açı) tasarımın **NN'siz saf FEA** analizinden gelir. Otomatik üretilmiş tam tablolar [SONUCLAR.md](SONUCLAR.md) dosyasında, matematiksel formülasyon [SPEC.md](SPEC.md) içindedir. Bu rapor yapılan seçimleri, SPEC'ten sapmaları ve sonuçların ne kadar güvenilir olduğunu açıklar. Tüm ham çıktılar CSV olarak `experiments/results/csv/` altındadır.

---

## 1. Özet

- **Model.** Q4 ortotropik membran elemanlı, adjoint duyarlılıklı, PyTorch içinde diferansiyellenebilir bir FEA çözücüsü yazıldı; ticari çözücü yok. Tasarım alanları (katman varlığı ρ_k, fiber açısı θ_k) bir sinir ağının çıktısıdır (TOuNN tarzı); optimize edilen şey ağın ağırlıklarıdır.
- **Doğrulama.** 141 otomatik test geçiyor (ML çalışmasınınkiler dahil): konsol kirişte Timoshenko'ya ikinci mertebe yakınsama, patch testi, rijit cisim modları, tüm gradyanlar için `gradcheck`, tam L-braket üzerinde Taylor kalan testi (eğim 2.00). Koşular bit düzeyinde tekrar üretilebilir.
- **Hipotez referansa bağlı.**
  - **Sabit 0° laminata göre:** fiber yönü optimizasyonunun rijitlik kazancı CFRP'de **6.3–8.1×** (medyan 6.8), GFRP'de **2.7–3.4×** (medyan 3.0). Aralıklar 3 × 3 tohum çiftinin tamamından gelir ve örtüşmez; E1/E2 oranı sırasıyla 17.6 ve 4.7. Bu referansla hipotez doğrulanıyor.
  - **Quasi-izotropik (QI) laminata göre:** kazanç iki malzemede aynı (medyan 1.76 ve 1.83, aralıklar örtüşüyor). Bu referansla hipotez doğrulanmıyor. Teorik üst sınır E1/E_QI (2.60 ve 2.04) iki malzemede E1/E2'den çok daha az farklı olduğu için bu beklenir (§5.3).
- **Ayrık açılar sürekliden kötü değil.** c(ayrık)/c(sürekli) oranı 0.84–1.14 (medyan ≈ 1). Kuramsal olarak sürekli mod en az ayrık kadar iyi olmalıdır; aradaki fark, sürekli açı probleminin çok sayıda yerel optimumu olduğunu gösterir (tohum yayılımı %21–27).
- **Tsai-Wu kısıtı (güvenlik katsayısı 1.5).**
  - **Düzeltme.** İlk sürüm gerilmeyi eleman merkezinde okuyordu; merkez, tek eleman inceliğindeki çubuklarda eğilme gerilmesini görmez (§3.5). Tüm sayılar 2×2 Gauss noktalarında yeniden hesaplandı. İlk sürümdeki "CFRP'de sağlandı (SF·S = 0.986)" sonucu bu okumayla **geçersiz**: aynı tasarımda SF·S = 1.46.
  - Kısıt da Gauss noktalarında okunarak CFRP + sürekli açı yeniden optimize edildi: h = 1 mm'de **sağlandı (SF·S = 0.951)**, ama compliance bedeli %21 değil **%68** (§5.4).
  - **Bu sonuç da mesh'ten bağımsız değildir.** Aynı tasarım h = 0.5 mm'de SF·S = 1.53, h = 0.25 mm'de 2.56 verir. İç köşe ve basamaklı (voksel) sınırlar lineer elastisitede gerilme tekilliği üretir; S mesh inceldikçe büyür (§7.1).
  - GFRP'de ve ayrık açı modunda kısıt hiçbir koşuda sağlanmadı; Gauss kısıtlı GFRP koşusu ~370. iterasyonda kararsızlaşıp çöktü (§5.4, §5.5, §7.2).
- **ML bileşeni.** Ağ bir regresyon modeli değildir; R² gibi bir uyum ölçüsü tanımsızdır (§6.1). Bunun yerine şunlar ölçüldü:
  - temsil hatası (gri–keskin c farkı),
  - yakınsama,
  - tohum ve yuvarlama hassasiyeti,
  - fiziksel geçerlilik: fiberler asal gerilme yönüne ortalama 0.5–0.6° içinde hizalı,
  - Fourier ölçeği σ ablasyonu: varsayılan σ = 4 en iyi seçim değil; σ = 1–2 ile c medyanı %18–20 daha düşük.
- **NN'siz klasik referans (§6.7).** Eleman başına değişken + yoğunluk filtresi, aynı FEA/kütle/Adam ile **daha rijit** (medyan c CFRP'de %25, GFRP'de %10 daha düşük) ve **çok daha tutarlı** (tohum yayılımı %2–3, NN'de %21–27) sonuç verdi. NN'nin üstünlüğü fiber alanının ~%40 daha düzgün olması, ek projeksiyonsuz ikili tasarım ve 7 kat az değişken.
- **Genelleme (§6.8).** Yük açısına koşullu tek ağ, 4 açıda eğitilip görülmemiş 3 açıda test edildi. Açı Fourier fazına katılınca (v2) ağ tasarımı açıya göre değiştiriyor; görülmemiş açılarda ayrı optimizasyondan %0–18 geride (ölçülmüş genelleme açığı). Daha basit sürüm açıyı yok saydı (underfitting), daha yüksek frekanslı sürüm ezberledi (test 1.5–2.2× kötü). Kazanç hız: eğitimden sonra yeni açı için tasarım < 1 s.

## 2. Problem

![Şekil 1](../experiments/results/day7/sekil1_problem.png)

*Şekil 1. Tasarım alanı. Dikey kolun üst kenarı ankastre; yatay kolun sağ ucunda 6 düğüme dağıtılmış 100 N aşağı yük. Kesik bölge pasif (ρ = 0).*

| | T300/5208 CFRP | E-cam/epoksi GFRP |
|---|---|---|
| E1 / E2 / G12 [GPa] | 181 / 10.3 / 7.17 | 38.6 / 8.27 / 4.14 |
| ν12 | 0.28 | 0.26 |
| Xt / Xc / Yt / Yc / S [MPa] | 1500 / 1500 / 40 / 246 / 68 | 1062 / 610 / 31 / 118 / 72 |
| yoğunluk [kg/m³] | 1590 | 1800 |
| E1/E2 | 17.6 | 4.7 |

Kaynak: A. K. Kaw, *Mechanics of Composite Materials*, 2. baskı, CRC Press, 2006, Tablo 2.1. Birimler kodun her yerinde mm, N, MPa (`cfao/config.py`).

Diğer parametreler:
- Mesh 100×100 Q4, h = 1 mm; 6400 aktif eleman, 20 320 serbest serbestlik derecesi.
- N_max = 4 potansiyel katman, t_ply = 0.125 mm.

**Kütle tanımı.** M* = 0.2 × (CFRP ile tüm aktif alan, 4 katman) = 1.018 g. Aynı M* iki malzemede de kullanılır.
- Sabit kütle sabit hacim demek değildir: V* = M*/ρ_malz.
- GFRP daha yoğun olduğu için daha az hacim alır: V*/V_dolu = 0.2 × 1590/1800 = 0.177.

## 3. Yöntem

### 3.1 Sonlu eleman modeli (`element.py`, `fea.py`)

**Eleman.**
- Bilineer izoparametrik Q4, düzlem gerilme, 2×2 Gauss integrasyonu.
- Membran rijitliği laminattan gelir: A = t_ply Σ_k w(ρ_k) Q̄(θ_k).
- Eleman matrisi, A'nın 6 bağımsız bileşeni için önceden hesaplanmış 6 baz matrisin lineer birleşimidir: K_e = Σ_c A_c K^(c). Bu birleşim vektörize einsum ile yapılır.

**Dönmüş rijitlik.** Q̄(θ), Tsai-Pagano invaryantlarıyla (c, s) = (cos2θ, sin2θ) cinsinden yazılır: cos4θ = 2c² − 1, sin4θ = 2sc. Böylece θ ile θ + π aynı fiber doğrusuna karşılık gelir ve açıda periyodiklik süreksizliği oluşmaz.

**Lineer çözüm.** `scipy.sparse.linalg.splu`, özel bir `torch.autograd.Function` içinde.
- İleri: K u = f.
- Geri (adjoint): Kᵀλ = ∂L/∂u çözülür; aynı LU faktörü `trans='T'` ile tekrar kullanılır.
- Gradyanlar: ∂L/∂K_e = −λ_e u_eᵀ ve ∂L/∂f = λ.
- Bu adjoint **bir kez** yazıldı. Compliance, Tsai-Wu P-normu ve kütle gradyanlarını autograd zincir kuralıyla hesaplar; hiçbir duyarlılık elle türetilmedi.

### 3.2 Laminat ve "değişken katman sayısı" (`laminate.py`)

Her katman için modifiye SIMP: w(ρ) = ρ_min + (1 − ρ_min) ρ^p.

**Önemli not (2B membran modeli).**
- **İstifleme sırası A matrisini etkilemez.** B ve D matrisleri (eğilme–uzama bağlaşımı, eğilme) bu kapsamda yoktur.
- Bu yüzden "değişken katman sayısı" fiilen **yerel laminat kalınlığı** demektir: Σ_k ρ_k × t_ply.
- Katmanların "sıra"sı yalnızca hangi açının hangi kalınlık payına sahip olduğunu belirler.

**B = 0 varsayımı ve fiziksel yorumu.** Farklı açılı katmanlar simetrik dizilmezse uzama–eğilme bağlaşımı
oluşur (B ≠ 0). Plaka eğilmeye serbestse düzlem içi rijitlik A değil A* = A − B D⁻¹ B olur ve
belirgin biçimde düşer. Ölçülen örnekler: [0/90] CFRP'de A*₁₁ %59.8, GFRP'de %31.7 düşer; [0/45] CFRP'de %51.7.
Yalnız A ile hesap bu durumda iyimser olur.

Bu yüzden modeldeki her "katman" **simetrik bir ince katman çifti** olarak yorumlanır. Model katmanı k (kalınlık
t_ply = 0.125 mm, açı θ_k), orta düzleme göre simetrik iki adet 0.0625 mm'lik θ_k katmanıdır; yerel laminat
[θ₁/…/θ_m]ₛ dizilimidir. Bu dizilimde:
- A = Σ_k 2·(t_ply/2)·Q̄(θ_k) = t_ply Σ_k Q̄(θ_k), yani koddaki A ile **birebir aynıdır**;
- kütle aynıdır;
- simetri gereği **B = 0** tam olarak sağlanır.

Bu yorumla raporlanan hiçbir sayı değişmez; fakat sonuçlar yalnız bu üretim varsayımı altında geçerlidir.
0.0625 mm, ticari "ince katman" (thin-ply) prepreg aralığındadır. Simetrik olmayan bir üretimde (ör. tek tek
0.125 mm'lik farklı açılı katmanlar) rijitlik raporlanandan düşük olur.

### 3.3 Sinir ağı parametrizasyonu (`network.py`)

Ağ zinciri: (x, y) → Fourier özellikleri γ(x) = [sin 2πBx, cos 2πBx], B ~ N(0, σ²), 64 frekans, σ = 4 → 3 × 64 SiLU MLP → başlıklar.

- **Fourier σ'nın rolü.** MLP'ler düşük frekansları tercih eder ("spectral bias"); σ, ağın temsil edebileceği en ince uzunluk ölçeğini belirler ve klasik yoğunluk filtresinin rolünü üstlenir. Ayrı bir filtre kullanılmadı. Bu iddia §6.6'da ölçüldü.
- **Katman varlığı.** ρ_k = ∏_{j≤k} sigmoid(z_j). Bu yapı 1 ≥ ρ_1 ≥ … ≥ ρ_N ≥ 0 sıralamasını *yapısal olarak* garanti eder.
- **Sürekli açı.** Katman başına (a, b) çıktısı → (c, s) = (a, b)/‖(a, b)‖.
- **Ayrık açı (DMO).** Aday açılar {0°, ±45°, 90°} üzerinde softmax(z/T); Q̄ = Σ_i w_i^{p_w} Q̄(θ_i).

### 3.4 Kütle kısıtı ve continuation (`optimize.py`)

**Optimizasyon ayarları.**
- Optimizör Adam, lr = 5·10⁻³. Compliance-only koşularda 400, Tsai-Wu koşularında 500 iterasyon üst sınırı.
- SIMP cezası p: 1 → 3, her 25 iterasyonda +0.5.
- Ayrık modda softmax sıcaklığı T: 1 → 0.05, 200 iterasyonda geometrik olarak.

**Kütle, compliance-only koşular.** Augmented Lagrangian; λ_M her 20 iterasyonda güncellenir (iç–dış döngü).

**Kütle, Tsai-Wu kısıtlı koşular.** Tam projeksiyon:
- Logit'lere bir kayma η eklenir; η, M(η) = M* denklemi bisection ile çözülerek bulunur (M(η) kesin artan olduğu için çözüm tekildir).
- η'nın ağ ağırlıklarına bağımlılığı kapalı fonksiyon teoremiyle türevlenir: dη/dz = −(∂M/∂z)/(∂M/∂η). Bu gradyan `gradcheck` ile doğrulandı.

### 3.5 Tsai-Wu kısıtı (`failure.py`)

**Gerilme hesabı.**
- ε, B u_e ile hesaplanır ve katman eksenine döndürülür; katman gerilmesi σ_k = Q ε_k.
- **Okuma noktası (sonradan düzeltildi).** Gün 5–7 optimizasyonları ε'u yalnız eleman merkezinde (ξ = η = 0)
  okudu. Q4'ün düzlem içi eğilme modunda (u_x ∝ ξη) merkezdeki şekil değişimi sıfırdır; bu yüzden tek eleman
  inceliğindeki çubuklarda eğilme gerilmesi görülmez. Ölçüm: tek eleman kalınlığında ince bir konsolda merkez
  okuması gerilmeyi ~0 verirken Gauss noktası kiriş kuramının %95.5'ini verir; 2 ve 4 eleman kalınlıkta
  merkez okuması da doğrulaşır (`test_failure.py`). **Raporlanan tüm Tsai-Wu sayıları artık 2×2 Gauss
  noktalarının en büyüğüdür** (`failure_report`); kısıtın kendisi `StressConfig.points` ile seçilir (§5.4).
- qp-gevşetmesi: σ̃ = ρ^q σ, q = 0.5 < p (Bruggi, 2008).

**Güç oranı.** FI yerine güç oranının tersi S = 1/R:
- a R² + b R − 1 = 0 denkleminden S = (b + √(b² + 4a))/2; a = kuadratik kısım, b = lineer kısım.
- S gerilmeye göre birinci dereceden homojendir (σ → λσ ⇒ S → λS) ve **S ≤ 1 ⇔ FI ≤ 1**. Bu yüzden güvenlik katsayısı SF·S ≤ 1 olarak doğrudan uygulanabilir. FI'da lineer terim yüzünden bu mümkün değildir.

**Ayrık modda hasar ölçüsünün interpolasyonu.** SPEC §5.1 gerilmeleri ortalar (σ = Σ w_i σ_i, sonra S(σ)). Bu, gri açılarda hasarı olduğundan küçük gösterir:
- S(σ) = ½(b + √(σᵀMσ)), M = ffᵀ + 4H. F12² < F11·F22 olduğundan H ≻ 0, dolayısıyla √(σᵀMσ) bir normdur ve S konvekstir.
- Jensen eşitsizliği: S(Σ w_i σ_i) ≤ Σ w_i S(σ_i). Örnek: saf kaymada ±45° yarı yarıya karışımında ortalama gerilme tam sıfırdır, oysa her iki adayın S'si > 0.05'tir (`test_failure.py`).
- Bu yüzden hasar ölçüsü interpole edilir: S = Σ w_i S(σ_i). Bu bir üst sınırdır; one-hot açılarda iki yöntem özdeştir. Seçim `stress.dmo_interp` alanıyla yapılır.

**Toplama.** P-normu, P = 8, Le et al. (2010) uyarlamalı normalizasyonuyla (α). Kısıt log formunda, h = ln(SF·α·G_P) ≤ 0, PHR augmented Lagrangian ile uygulanır. Not: α her iterasyonda güncellendiği için kısıt fonksiyonu iterasyonlar boyunca sabit değildir; bu, Le et al.'ın da kabul ettiği bir sezgiseldir ve yakınsama garantisi vermez.

**Yük giriş tekilliği.** Yük düğümlerine 3 mm'den yakın elemanlar kısıttan hariç tutulur (Le et al., 2010). Bu elemanlardaki S ayrıca raporlanır.

### 3.6 İki aşamalı ayrık yöntem (`optimize.py`: `init_net`, `fixed_ang`)

Ayrık modda Tsai-Wu kısıtının kök sorunu, düşük T'de açı seçiminin neredeyse süreksiz olmasıdır (§5.5). İki aşamalı yöntem:
- **Aşama 1:** olağan ayrık koşu (açılar + topoloji, kısıtla): hasar ölçüsü interpolasyonu, t_iters = 450, T_end = 0.005, kısıt sonrası lr × 0.1, 500 iterasyon.
- **Aşama 2:** açılar aşama 1'in argmax'ında one-hot olarak sabitlenir; ağ aşama 1 ağırlıklarından başlar ve yalnızca ρ_k çıktısı kullanılır. Kısıt baştan tam devrede (λ, α devralınır), lr = 5·10⁻⁴, en fazla 400 iterasyon.
- Açılar sabitken kalan problem ρ'da pürüzsüzdür; bedeli, açıların artık kısıta göre uyarlanamamasıdır.

### 3.7 Son işlem (`postprocess.py`)

1. ρ > 0.5 eşiklemesiyle ikili tasarım; ayrık modda argmax(w).
2. Ağ olmadan, p = 1 ile saf FEA. c, S ve FI buradan hesaplanır.
3. Eşikleme kütleyi en fazla ~%1 değiştirir; keskin tasarımın M/M* değeri ayrıca raporlanır.

### 3.8 SPEC'ten bilinçli sapmalar

| SPEC | Uygulanan | Gerekçe (ölçüm) |
|---|---|---|
| DMO cezası p_w = p | p_w = 1 | Konsol, CFRP: p_w = p → c = 65.8; p_w = 1 → c = 44.8. Softmax sıcaklığı zaten one-hot'a zorluyor; p_w > 1 açıları erken donduruyor. |
| λ her iterasyonda güncellenir | Her 20 iterasyonda (iç–dış döngü) | Her iterasyonda güncellemede kütle 0.2–2.0 M* arasında salındı. |
| Kütle AL ile (TW koşularında da) | TW koşularında tam projeksiyon | İki AL çarpanı (kütle ve TW) yarışıyor; ikisi de ihlal edilmiş tasarımlar çıkıyordu. |
| FI ≤ 1 | S = 1/R, SF·S ≤ 1, SF = 1.5 | S homojen; güvenlik katsayısı tutarlı uygulanabiliyor. SPEC §5 bu seçeneği açıkça bırakıyor. |
| Kısıt baştan aktif | Kısıt it 150'de açılır, μ 50 iterasyonda rampalanır; aktivasyonda Adam sıfırlanır | Baştan aktif kısıtla kütle 1.8 → 0.68 M* arasında salındı ve keskin tasarım kopuk çıktı. |
| DMO'da σ = Σ w_i σ_i (§5.1) | S = Σ w_i S(σ_i) | Jensen: gerilme ortalaması iyimser; gri açılarla sağlanan kısıt, açılar kesinleşince S 5 katına sıçradı (§5.5). |

## 4. Doğrulama

Tüm testler `.venv\Scripts\python -m pytest` ile çalışır: 141 test, yaklaşık 70 s. Gauss noktası gerilmeleri (`test_failure.py`: merkezin Q4 eğilme modunu görmediği, ince konsolda kiriş kuramıyla uyum, Gauss'lu P-norm `gradcheck`), klasik referans (`test_direct.py`: filtre özellikleri, `gradcheck`) ve koşullu ağ (`test_conditional.py`: φ = 0'da yük bit düzeyinde aynı, koşulsuz ağ yeni seçenekten etkilenmiyor) testleri dahil.

| Kontrol (SPEC §10) | Test / script | Sonuç |
|---|---|---|
| Rijit cisim modları | `test_element.py` | BC'siz K'nin tam 3 sıfır özdeğeri var |
| Patch testi (çarpık, anizotrop) | `test_patch.py` | Sabit gerilme 10⁻¹² hassasiyetle üretiliyor |
| Konsol kiriş, θ = 0° ve 90° | `test_beam.py`, `day1_verification.py` | En ince mesh Timoshenko'ya %0.02–0.07 yakın, yakınsama mertebesi ≈ 2; θ = 90° E2 davranışı |
| Q̄ invaryant = klasik T⁻¹QT⁻ᵀ | `test_materials.py` | Makine hassasiyetinde eşit; Kaw Örnek 2.6/2.7 tekrar üretiliyor |
| gradcheck: compliance, kütle, G_TW (iki ayrık interpolasyon), NN, projeksiyon | `test_adjoint.py`, `test_failure.py`, `test_network.py`, `test_projection.py` | Hepsi geçiyor (float64) |
| ∂c/∂K_e = −u_e u_eᵀ; ∂c/∂ρ analitik | `test_adjoint.py` | 10⁻¹⁰ |
| Tam L-braket adjoint'i | `day2_adjoint_check.py` | Taylor kalanı eğimi 2.00 (iki malzeme) |
| İki aşamalı yöntemde açılar sabit, ağ kopyalanıyor | `test_discrete.py` | lr = 0 ile aşama 1 tasarımı aynen; açılar değişmiyor |
| Raporlanan koşuların ayarları config'te mi | `test_config.py` | 24 sonuç dosyasının kayıtlı config'i hazır ayarlarla eşleşiyor |
| Tekrar üretilebilirlik | `reproduce_check.py` | İki koşu şimdiki kodla bit düzeyinde aynı c'yi veriyor |
| NN'siz yeniden analiz | `analiz.py`, `export_csv.py`, `day7_figures.py` | Her şekildeki ve CSV'deki c kayıtlı c ile 10⁻⁸ içinde (assert) |
| Mesh bağımlılığı | `analiz.py` (Şekil I) | c O(h) ile yakınsıyor; S yakınsamıyor (§7.1) |

**Konsol kirişte FEA–Euler-Bernoulli farkı.** En ince mesh'te %1.9 (θ = 0°). Bu bir hata değildir: E1/G12 = 25 olduğu için kayma şekil değiştirmesi belirgindir; Timoshenko (κ = 5/6) ile fark %0.02'ye iner. θ = 90°'de E2/G12 ≈ 1.4 olduğundan iki kiriş teorisi örtüşür.

**Neden sonlu fark yerine Taylor testi.** L-braket üzerinde merkezî sonlu fark ~10⁻⁵ göreli fark verdi; h taramasındaki V-eğrisi bunun yuvarlama hatası olduğunu gösterdi. Gradyan doğruysa Taylor kalanı |c(ρ + hδ) − c(ρ) − h ∇c·δ| O(h²) ile azalır; gözlenen eğim iki malzemede de 2.00.

## 5. Sonuçlar

### 5.1 Tüm karşılaştırmalar

![Şekil A](../experiments/results/analiz/A_tum_karsilastirmalar.png)

*Şekil A. Tüm durumlar, aynı kütle M*. Sol: compliance (log). Sağ: Tsai-Wu SF·S_max (log, h = 1 mm); yeşil bölge kısıtın sağlandığı bölge. Compliance-only modlarda 3 tohum, Tsai-Wu koşularında tek tohum.*

Şekil A raporun tüm karşılaştırmasını tek grafikte verir. Okuma sırası:
- **Malzeme.** Her durumda GFRP (turuncu) CFRP'den (mavi) 3–5 kat daha esnek ve daha yüksek gerilmeli.
- **Açı serbestliği.** sürekli θ ≈ ayrık θ < QI < sabit 0°. CFRP'de sıralama farkı GFRP'den büyük (hipotez, §5.3).
- **Rijitlik–mukavemet çatışması.** Compliance-only tasarımların hiçbiri SF·S ≤ 1'i sağlamaz. Kısıt eklenince c artar. Şekildeki Gün 6 Tsai-Wu koşuları (kısıt merkezde) Gauss okumasıyla hiçbir durumda yeşil bölgeye girmez; giren tek tasarım, kısıtın Gauss noktalarında okunduğu CFRP sürekli θ yeniden koşusudur (§5.4, şekilde yok).

### 5.2 Compliance-only tasarımlar ve topoloji

![Şekil G](../experiments/results/analiz/G_topoloji_galerisi.png)

*Şekil G. Topolojiler (tohum 0). Gri ton = yerel katman sayısı; çizgiler = 1. katmanın fiber yönü. Başlıkta keskin c ve SF·S.*

| malzeme | sürekli θ | ayrık θ (DMO) | quasi-izotropik | sabit 0° |
|---|---|---|---|---|
| CFRP, c [N·mm], tohum 0 / 1 / 2 | 61.1 / 52.3 / 66.5 | 59.3 / 55.9 / 58.5 | 107.4 | 421.9 / 417.3 / 416.4 |
| GFRP, c [N·mm], tohum 0 / 1 / 2 | 280.5 / 250.5 / 231.6 | 255.2 / 254.8 / 263.3 | 459.1 | 789.3 / 748.9 / 744.9 |
| tohum yayılımı (max/min), CFRP / GFRP | 1.27 / 1.21 | 1.06 / 1.03 | — | 1.01 / 1.06 |

**Topoloji gözlemleri** (ölçüler `analiz.json`, `topoloji`):
- Tüm compliance-only tasarımlar tek parça (CFRP); boşluk oranı aktif alanın %27–47'si. Kütle oranı 0.2 < 1/N_max = 0.25 olduğu için optimizör boşluk açmak zorundadır (Gün 3'te mf = 0.4 ile boşluk oranı 0 çıkmıştı).
- **Sürekli ve ayrık θ:** yük yolları, iç köşeden yatay kolun alt kenarına uzanan eğri bir "kemer" ve kafes çubuklarıdır. Fiberler bu çubuklar boyunca uzanır.
- **Kalınlık kullanımı ile açı serbestliği ters orantılı** (Şekil H). Sürekli θ'da dolu alanın %91'i tek katmandır. Açı seçemeyen QI ve sabit 0° tasarımları ise dolu alanın %10–17'sini **4 katmanlı ince şeritlere** ayırır: dikey kolun iki kenarı. Bu, kiriş başlığı (flanş) mantığıdır. Eğilmeyi taşıyan malzeme tarafsız eksenden uzağa konur; fiber yönü serbest olmayınca optimizör rijitliği kalınlık dağılımıyla arar.
- **Sabit 0°'de** dikey kolda fiberler yüke diktir (eğilme gerilmesi düşey). Optimizör bu kolu iki kalın kenar şeridine dönüştürür.

![Şekil H](../experiments/results/analiz/H_katman_dagilimi.png)

*Şekil H. Dolu elemanlarda katman sayısı dağılımı.*

### 5.3 Hipotez testi

![Şekil D](../experiments/results/analiz/D_tohum_hipotez.png)

*Şekil D. Sol: tohum yayılımı. Sağ: c(referans)/c(sürekli θ), tüm tohum çiftleri üzerinden (nokta = medyan, çizgi = min–max).*

| malzeme | E1/E2 | c(sabit 0°)/c(θ opt) | c(QI)/c(θ opt) | c(ayrık)/c(sürekli) |
|---|---|---|---|---|
| CFRP | 17.57 | 6.26 – **6.83** – 8.06 | 1.61 – **1.76** – 2.05 | 0.84 – **0.96** – 1.13 |
| GFRP | 4.67 | 2.66 – **2.99** – 3.41 | 1.64 – **1.83** – 1.98 | 0.91 – **1.02** – 1.14 |

*min – medyan – max, 9 tohum çifti (QI: 3).*

**Sonuç, referansa göre.**
- **Sabit 0°'ye göre:** kazanç CFRP'de GFRP'den belirgin biçimde büyük; aralıklar örtüşmez, tohum seçimi sonucu değiştirmez. Hipotezle **tutarlı**.
- **QI'ye göre:** kazanç iki malzemede aynıdır (≈ 1.8×). Hipotez bu referansla **doğrulanmaz**.

**Teorik çerçeve.** Bir elemandaki gerilme tek eksenli ve fiber yönündeyse, aynı malzeme miktarı için rijitlik oranı şunlarla sınırlıdır:
- optimize fiber / sabit 0° için **E1/E2** (yük yolunun tamamı fiberlere dik olsaydı): CFRP 17.6, GFRP 4.7;
- optimize fiber / QI için **E1/E_QI**, E_QI = (U1² − U4²)/U1 (Tsai-Pagano invaryantları): CFRP 2.60, GFRP 2.04.

**QI referansı neyi temsil ediyor?** "QI" modunda her katman, U1–U5 invaryantlarından gelen *yayılmış*
(homojenleştirilmiş) quasi-izotropik rijitliğe sahiptir. Bu, gerçek bir QI laminatın birim kalınlık başına
A matrisine eşittir; ancak tek bir 0.125 mm katman QI olamaz. Gerçek bir QI laminat en az [0/±45/90]ₛ gibi
8 katman (≈ 1 mm) gerektirir. QI tasarımlarının dolu alanının %88–90'ı tek katmandır, yani bu tasarımlar
o kalınlıkta üretilemez.

Bu referans bu yüzden **ideal bir alt sınır** olarak okunmalı: gerçek QI laminatın kalınlık çözünürlüğü
olmadan elde edilebilecek en iyi QI rijitliği. Bu idealleştirme QI'yi gerçekte olabileceğinden *güçlü* gösterir;
dolayısıyla "QI'ye göre kazanç" sayıları (1.76 ve 1.83) **tutucudur**. Gerçek bir QI laminatla kazanç bundan
küçük değil, büyük olur.

Gözlenen kazanç her iki sınırın da altındadır, çünkü yük yolları her yerde tek eksenli değildir (kesme taşıyan kafes bölgeleri) ve sabit 0° tasarımı yük yollarının bir kısmında fiberleri zaten doğru yönde tutar. Gözlenen kazancın sınıra oranı CFRP'de 6.8/17.6 = 0.39, GFRP'de 3.0/4.7 = 0.64 (sabit 0°); 1.76/2.60 = 0.68 ve 1.83/2.04 = 0.90 (QI). Sabit 0°'ye göre büyük fark çoğunlukla CFRP'nin enine rijitliğinin çok düşük olmasından gelir. Yani hipotez "anizotropi arttıkça yanlış yönlenmiş fiberin cezası artar" biçiminde doğrudur. "Anizotropi arttıkça yönlendirmenin izotropik bir laminata göre kazancı artar" biçiminde ise bu veride doğrulanmaz.

Kanıt gücü sınırlıdır: iki malzeme, bir geometri, üç tohum.

**Önceki sürümde düzeltilen abartı.** Raporun ilk sürümü oranları en iyi tohum / en iyi tohum ile veriyordu (CFRP 7.9×, GFRP 3.2×). Bu, her iki tarafta en iyi şansı seçtiği için yanlı bir tahmindir. Yukarıdaki tablo tüm çiftlerin dağılımını verir; en iyi–en iyi oranı yalnızca SONUCLAR.md'de bilgi için durur.

**Ayrık ≈ sürekli.** Ayrık kümede sürekli kümenin alt kümesidir; global optimumda c(sürekli) ≤ c(ayrık) olmalıdır. Gözlenen medyan oran ≈ 1, sürekli açı optimizasyonunun global optimumdan uzak yerel optimumlarda kaldığını gösterir (§6.4).

### 5.4 Tsai-Wu kısıtı (sürekli açı)

![Şekil 6](../experiments/results/day7/sekil6_tsaiwu.png)

*Şekil 6. Sürekli θ, tohum 0. Üst satır: tasarım. Alt satır: S = 1/R alanı (SF uygulanmamış). Renk çubuğundaki yeşil çizgi izin verilen S = 1/SF = 0.67; daire, kısıt bölgesindeki kritik eleman.*

Tüm S değerleri keskin tasarımın h = 1 mm'de, 2×2 Gauss noktalarının en büyüğüdür (`gauss_yeniden_analiz.py`).
"Kısıt merkezde" satırları Gün 6 koşularıdır: optimizasyon kısıtı eleman merkezinde okudu. "Kısıt Gauss'ta" satırları
kısıtın da Gauss noktalarında okunduğu yeniden koşulardır (`run_tsaiwu_gauss.py`, `results/tsaiwu_gauss/`). Parantez
içi: eski merkez okuması.

| malzeme | kısıt | c [N·mm] | M/M* | SF·S_max | iç köşe S | kritik nokta | sağlandı mı (h = 1 mm) |
|---|---|---|---|---|---|---|---|
| CFRP | yok | 61.09 | ≈ 1 | 1.81 (1.57) | 1.16 | (66.5, 11.5) | hayır |
| CFRP | Tsai-Wu, kısıt merkezde | 73.70 | 0.994 | 1.46 (0.986) | 0.97 | (40.5, 39.5) | **hayır** (ilk sürümde "evet") |
| CFRP | **Tsai-Wu, kısıt Gauss'ta** | 102.92 | 0.993 | **0.951** | 0.63 | (39.5, 40.5) | **evet** |
| GFRP | yok | 280.5 | ≈ 1 | 4.89 (3.91) | 3.26 | (39.5, 39.5) | hayır |
| GFRP | Tsai-Wu, kısıt merkezde | 572.5 | 0.998 | 4.67 (2.76) | 3.11 | (39.5, 40.5) | hayır |
| GFRP | Tsai-Wu, kısıt Gauss'ta | 2773 | 0.999 | 20.3 | 10.8 | (53.5, 8.5) | hayır (koşu çöktü) |

**CFRP.**
- Merkez okumalı kısıt, gerçek (Gauss) gerilmeyi 1.81'den 1.46'ya indirdi ama sağlamadı. Merkez okuması kısıtın sağlandığını sanıyordu, çünkü iç köşedeki ince elemanlarda eğilme gerilmesini görmüyordu.
- Kısıt Gauss noktalarında okununca kısıt sağlandı (SF·S = 0.951). **Bedeli büyük:** c, kısıtsız tasarıma göre %68 arttı (merkez okumalı koşuda %21'di). Kritik nokta iç köşe.
- Optimizör gerilmeyi düşürmek için köşe çevresinde ve alt kolda **laminatı yerel olarak kalınlaştırıyor** (Şekil 6, 2. katman adaları). Değişken kalınlıklı laminatta bu, gerilme azaltmanın geometriden daha ucuz bir yolu.
- Yük giriş bölgesinde (kısıttan hariç tutulan elemanlarda) S = 2.88 (Gauss kısıtlı tasarım). Bu tekil bir değerdir; gerçek bir parçada yük giriş detayı ayrıca tasarlanmalıdır.
- Şekil 6 hâlâ merkez okumalı Gün 6 tasarımını gösterir (S alanı Gauss ile yeniden çizildi); Gauss kısıtlı tasarım `results/tsaiwu_gauss/cfrp_continuous_tsaiwu_gauss.png`.

**GFRP.**
- Merkez okumalı kısıt, Gauss gerilmesini yalnızca %4 azalttı (S 3.26 → 3.11); ilk sürümdeki "%29 azalma" merkez okumasından geliyordu. Bedeli büyük: c iki katına çıktı ve topoloji dağıldı (13 kopuk parça, dolu alanın %3'ü).
- Gauss kısıtlı koşu ~365. iterasyona kadar benzer bir yol izledi (c ≈ 450, normalize kısıt ölçüsü ≈ 2.3), sonra ~370. iterasyonda ani bir sıçramayla çöktü (ölçü ~1000'e, c ~4000'e çıktı) ve toparlanmadı (`results/tsaiwu_gauss/gfrp_continuous_tsaiwu_gauss_gecmis.png`). Bu yöntemin kararsızlığıdır, GFRP'nin fiziksel bir sonucu değildir.
- GFRP'nin enine çekme mukavemeti (Yt = 31 MPa) düşük. Compliance-only tasarımda bile S = 3.3, yani güvenlik katsayısı olmadan bile kırılıyor. Bu kütlede uygun bir tasarımın var olup olmadığını bu çalışma göstermez (§7.2).

### 5.5 Ayrık açılar + Tsai-Wu

Tek aşamalı yöntem iki malzemede de başarısız: CFRP SF·S = 16.8, GFRP 77.8 (Gauss okuması; merkezde 13.5 ve 56.1). Aşağıdaki maddelerdeki SF·S değerleri, koşu sırasındaki karar mantığını anlatmak için **koşuların merkez okumalı değerleridir**; Gauss değerleri SONUCLAR.md §5'te (hepsi daha yüksek, hiçbiri sağlanmıyor). Gün 7'de bu başarısızlığın nedenleri tek değişkenli denemelerle incelendi ([SONUCLAR.md](SONUCLAR.md) §5, 10 koşu):

1. **Gerilme interpolasyonu iyimser** (§3.5, Jensen). Optimizör kısıtı gri açılarla sağladı, açılar one-hot olunca S sıçradı (keskin SF·S 8.4–8.7). Hasar ölçüsü interpolasyonuna geçildi. **(Hata 1, düzeltildi.)**
2. **Kısıt açılırken tasarım yıkıldı.** Kısıt açılırken Adam sıfırlanıyor; ilk adımlarda her ağırlık ~lr kadar oynuyor ve ayrık modda logit/T ölçeklemesi bunu 1/T kat büyütüyor. Kısıt sonrası lr × 0.1 (`stress.lr_factor`) ile kararlı hâle geldi.
3. **Durma kuralı kısıtı görmüyordu.** Bir koşu ihlal edilmiş kısıtla durmuştu; artık durmak için kısıtın sağlanması şart (`allows_stop`). **(Hata 2, düzeltildi.)** Yeni koşularda erken duran tek koşu (it 296), kısıtı *gri* tasarımda sağlamıştı. Açılar gri kaldığı için (açı griliği 0.06) keskin tasarımda SF·S = 2.1 çıktı.
4. **T_end = 0.005:** açılar optimizasyon içinde kesinleşiyor. Keskin SF·S: 500 iterasyonda 1.15, 700'de 1.64, 1000'de 3.95.
5. **Sonuç durma noktasına bağlı, yani yöntem yakınsamış değil.** Düşük T'de tek bir logit farkının işaret değiştirmesi rijitliği ve gerilmeyi sıçratıyor; gradyan bunu önceden göremiyor.

**İki aşamalı yöntem** (§3.6, `results/day7_dondurulmus/`):

| malzeme | aşama | iterasyon | c [N·mm] | SF·S_max | sağlandı mı |
|---|---|---|---|---|---|
| CFRP | 1 | 500 | 79.2 | 1.50 (1.148) | hayır |
| CFRP | 2 | 400 (üst sınır) | 84.6 | **1.35** (1.039) | hayır (%35 aşım; merkezde %4) |
| GFRP | 1 | 500 | 339.6 | 3.31 (2.566) | hayır |
| GFRP | 2 | 400 (üst sınır) | 390.5 | 3.06 (2.416) | hayır |

*SF·S: Gauss okuması; parantez içi eski merkez okuması.*

Açıları dondurmak SF·S'yi düşürdü ama iki malzemede de kısıtı sağlamadı. İkinci aşama 400 iterasyonda G'yi yavaşça azaltmaya devam ediyordu (Şekil B), yani daha uzun koşu yardımcı olabilir. Açılar sabit olduğu için yöntemin ulaşabileceği alt sınır aşama 1'in açı seçimine bağlıdır.

## 6. ML bileşeninin değerlendirilmesi

### 6.1 Neden R² (veya doğruluk, test hatası) yok

§5'teki koşularda sinir ağı bir **regresyon modeli değildir**. Veri kümesi, etiket, eğitim/test ayrımı yoktur (eğitim/test ayrımı olan bir görev §6.8'de ayrıca incelendi). Ağ, tek bir optimizasyon probleminin tasarım değişkenlerini yeniden parametrize eder: ρ(x; W), θ(x; W). Kayıp fonksiyonu fiziksel amaçtır (compliance + kısıtlar) ve ağ "veriye uymaz", amacı minimize eder. Bu yüzden R², MSE ya da genelleme hatası tanımsızdır. Yapay olarak hesaplansa da yanıltıcı olurdu; örneğin gri ve keskin c değerleri arasında R² 1'e çok yakın çıkardı, çünkü c değerleri 50–4000 aralığına yayılıyor.

Bunların yerine, bir yeniden parametrizasyondan beklenen dört özellik ölçüldü:

| Soru | Ölçü | Bölüm |
|---|---|---|
| NN'nin gri çıktısı ikili tasarımı iyi temsil ediyor mu? | c_keskin / c_gri − 1, grilik | §6.2 |
| Optimizasyon yakınsadı mı? | son 50 iterasyonda göreli Δc | §6.3 |
| Sonuç başlangıca ne kadar duyarlı? | 3 tohum yayılımı, 10⁻¹⁶ düzeyinde girdi bozulması | §6.4 |
| Öğrenilen alan fiziksel olarak anlamlı mı? | fiber – asal gerilme hizalanması | §6.5 |
| Mimari seçim (σ) sonucu nasıl etkiliyor? | σ ablasyonu, 3 tohum | §6.6 |

### 6.2 Temsil: gri ↔ keskin tasarım

![Şekil C](../experiments/results/analiz/C_gri_keskin_farki.png)

*Şekil C. Raporlanan (eşiklenmiş) tasarımın compliance'ının NN'nin gri çıktısına göre farkı.*

- **Sürekli θ, QI, sabit 0° ve tüm Tsai-Wu koşuları:** fark −2.3% ile 0 arasında. Keskin tasarım biraz *daha* rijittir, çünkü yeniden analiz p = 1 ile yapılır, gri tasarım ise SIMP p = 3 ile ara yoğunlukları cezalandırır. Grilik 0.002–0.025, yani NN çıktısı neredeyse ikili.
- **Ayrık θ, CFRP, compliance-only:** fark **+5 ile +13%**. Sebep açı griliğidir (son iterasyonda 0.04–0.09). p_w = 1 ile gri tasarım aday açıların lineer karışımını kullanır; eşikleme tek açı seçince rijitlik kaybolur. Raporlanan sayılar keskin olduğu için sonuç yanlı değildir, ama ayrık modda T_end = 0.05'in açıları tam kesinleştirmeye yetmediğini gösterir. GFRP'de aynı fark ≈ 0 (açı griliği 0.004–0.012).

### 6.3 Yakınsama

![Şekil B](../experiments/results/analiz/B_yakinsama.png)

*Şekil B. Sol, orta: c(it)/c(son), tohum 0. Sağ: Tsai-Wu ölçüsü (gri tasarım, SF dahil; 1 = sınır).*

- p continuation basamaklarında (her 25 iterasyon) c sıçrar; bu beklenir, çünkü amaç fonksiyonu değişir.
- **Koşuların çoğu durma kriterine değil iterasyon sınırına ulaştı.** Son 50 iterasyondaki göreli Δc: CFRP sürekli %0.5–1.9, GFRP sürekli %0.2. Durma kriteriyle duran koşularda bile (sabit 0°, QI) %0.5–1.3 (kriter iterasyon başına 10⁻⁴; yavaş kayma bunu geçebiliyor). Raporlanan c değerleri bu nedenle **%1–2 belirsizlik** taşır. Bu, tohum yayılımından (%21–27) ve hipotezdeki farklardan çok küçüktür.
- Tsai-Wu: CFRP sürekli kısıt açıldıktan (it 150) yaklaşık 50 iterasyon sonra G ≈ 1'e oturur. GFRP sürekli 500 iterasyon boyunca 2–3'te salınır ve büyük sıçramalar yapar (it 160, 270). Bu, kısıtın AL çarpanıyla topoloji arasındaki çatışmanın izidir.

### 6.4 Kararlılık: tohum ve yuvarlama hassasiyeti

- **Tohum (ağın başlangıç ağırlıkları):** sürekli θ'da c'nin max/min oranı CFRP 1.27, GFRP 1.21; ayrıkta 1.03–1.06; sabit 0°'de 1.01–1.06. Sürekli açı problemi açıkça konveks değil. Bu nedenle tüm karşılaştırmalar dağılım olarak verildi (§5.3).
- **Yuvarlama hassasiyeti (bu çalışmada rastlantısal olarak ölçüldü).** CFRP yoğunluğu 1600'den 1590 kg/m³'e düzeltildi. M* CFRP yoğunluğuyla tanımlandığı için CFRP problemi *matematiksel olarak aynıdır*; yalnızca kütle oranındaki kayan nokta yuvarlaması (~10⁻¹⁶) değişir. Buna rağmen:

| CFRP koşusu | ρ = 1600 | ρ = 1590 | fark |
|---|---|---|---|
| sürekli θ, c | 62.30 | 61.09 | −1.9% |
| ayrık θ, c | 58.51 | 59.26 | +1.3% |
| sürekli θ + TW, SF·S | 0.980 | 0.986 | +0.6% |
| ayrık + TW, 500 it, SF·S | 1.43 | 1.15 | −20% |
| ayrık + TW, 1000 it, SF·S | 8.27 | 3.95 | −52% |

  *Bu tablodaki SF·S değerleri koşu anındaki merkez okumasıdır; burada yalnızca aynı ölçünün iki koşu arasındaki kararlılığı karşılaştırılıyor.*

  Yani optimizasyon **kaotiktir**: 10⁻¹⁶'lık bozulma 400 iterasyonda büyür. Compliance-only ve sürekli Tsai-Wu sonuçları bu bozulmaya karşı %2 içinde kararlı. Ayrık Tsai-Wu sonuçları ise tamamen kararsız; tek bir koşunun SF·S değeri anlamlı bir ölçü değildir. Tüm sayılar 1590 kg/m³ ile yeniden üretildi (§7.4).

### 6.5 Fiziksel geçerlilik: fiber – asal gerilme hizalanması

![Şekil E](../experiments/results/analiz/E_fiber_gerilme_hizalanmasi.png)

*Şekil E. Sol: fiber yönü ile mutlakça en büyük asal gerilme yönü arasındaki farkın, şekil değiştirme enerjisiyle ağırlıklı birikimli dağılımı. Sağ: 1. katmanda farkın alanı.*

Ağa asal gerilme yönleri hiç verilmedi; yalnızca compliance minimize edildi. Kuvvetli ortotropik malzemede compliance optimumunda fiber yönü asal gerilme yönüyle çakışır (Pedersen, 1989). Öğrenilen açı alanının bu koşulu sağlaması, NN'nin fiziksel olarak doğru bir çözüm bulduğunun bağımsız bir kanıtıdır:

| tasarım | enerji ağırlıklı ortalama fark | enerjinin < 5° farkla taşınan payı |
|---|---|---|
| CFRP / GFRP sürekli θ | **0.53° / 0.62°** | %99.7 / %99.6 |
| CFRP / GFRP ayrık θ | 4.0° / 5.1° | %70 / %64 (aday küme 45° aralıklı; en kötü durum 22.5°) |
| CFRP / GFRP sabit 0° | 70° / 70° | %3 / %2 (referans: hizasız) |

Not: bu bir gereklilik koşuludur (durağanlık); global optimallik kanıtı değildir. Tohum yayılımı, hizalı ama farklı topolojilere sahip birçok yerel optimum olduğunu gösterir.

### 6.6 Mimari: Fourier özellik ölçeği σ (ablasyon)

![Şekil F](../experiments/results/analiz/F_fourier_sigma_ablasyonu.png)

*Şekil F. CFRP, sürekli θ, compliance-only; her σ için 3 tohum. Yalnızca σ değişir.*

| σ | c [N·mm] min – medyan – max | kopuk parça sayısı | boşluk bölgesi sayısı |
|---|---|---|---|
| 1 | 48.6 – **49.1** – 51.9 | 1 | 5–6 |
| 2 | 47.7 – **50.0** – 60.7 | 1 | 8 |
| 4 (varsayılan) | 52.3 – **61.1** – 66.5 | 1 | 7–12 |
| 8 | 75.4 – **83.4** – 86.7 | 4–12 | 44–132 |
| 16 | 100.3 – **100.3** – 115.8 | 76–190 | 678–937 |

- **σ, filtre yarıçapının rolünü gerçekten üstleniyor** (§3.3'teki iddia doğrulandı). σ büyüdükçe ağ daha yüksek frekanslı alanları temsil eder. σ ≥ 8'de tasarım yüzlerce küçük boşluk ve kopuk adacık içeren "gürültülü" bir yapıya dönüşür ve c 1.4–1.6 kat kötüleşir. Bu, filtresiz SIMP'teki dama tahtası/mesh bağımlılığı davranışının NN karşılığıdır.
- **Varsayılan σ = 4 en iyi seçim değil.** σ = 1–2 ile c medyanı %18–20 daha düşük ve topoloji daha sade. σ = 4, Gün 3'te konsol/MBB'de seçilmişti ve L-brakette ayarlanmadı.
- **Neden tüm koşular σ = 2 ile tekrarlanmadı:** σ'yı aynı problemin sonucuna bakarak seçip sonra bu sonucu raporlamak, test verisiyle hiperparametre ayarlamaya eşdeğer bir seçim yanlılığı olurdu. Rapordaki karşılaştırmaların hepsi aynı (önceden seçilmiş) σ = 4 ile yapıldığı için kendi içinde adildir. σ = 2 ile sürekli modun c'si düşeceğinden, hipotezdeki kazanç oranları muhtemelen *artar*; sonuç yönünü değiştirmez.

### 6.7 NN gerçekten bir şey katıyor mu? NN'siz klasik referans

![Şekil J](../experiments/results/analiz/J_nn_ve_dogrudan.png)

*Şekil J. Aynı FEA, kütle kısıtı (AL), continuation ve Adam; tek fark parametrizasyon. Nokta = bir tohum.*

**Referans (`cfao/direct.py`).** Her eleman ve katman için doğrudan değişken: ρ için logit z, açı için (a, b). Uzunluk ölçeği klasik yoğunluk filtresiyle verilir: ρ̃ = H ρ, H_ij ∝ max(0, r − |x_i − x_j|), r = 2.5 mm, yalnız aktif elemanlar (Bruns & Tortorelli 2001); açı vektörü (a, b) aynı filtreyle düzgünleştirilip normalize edilir. Öğrenme hızı CFRP tohum 0'da {0.02, 0.05, 0.1} arasından seçildi (c = 49.7 / 46.8 / 46.9 → 0.05). Klasik tasarımlar daha gri kaldığı (grilik 0.11–0.15, NN'de ≤ 0.016) ve 0.5 eşiğinde kütle M*'ı %0.7–2.5 aştığı için karşılaştırma **kütle eşitlenmiş eşikle** yapıldı: eşik, keskin kütle M*'a eşit olacak şekilde seçildi (iki yönteme aynı işlem).

| | CFRP c (3 tohum, kütle eşit) | GFRP c | tohum max/min | fiber pürüzlülüğü* | parametre |
|---|---|---|---|---|---|
| NN (σ = 4) | 52.3 / **61.2** / 66.5 | 231.9 / **250.7** / 280.6 | 1.21–1.27 | 3.4–4.8° | 17 356 |
| Klasik + filtre | 45.5 / **46.0** / 47.2 | 225.7 / **226.6** / 232.4 | 1.02–1.03 | 5.3–7.2° | 120 000 |

*\*Komşu dolu elemanlar arasında 1. katman fiber açısı farkının ortalaması (mod 180°).*

- **Rijitlikte klasik yöntem daha iyi.** Medyan c CFRP'de %25, GFRP'de %10 daha düşük. Fark tohum yayılımından büyük; sonuç anlamlı.
- **Tutarlılıkta klasik yöntem çok daha iyi.** Tohum yayılımı %2–3, NN'de %21–27. §6.4'teki yüksek tohum duyarlılığının kaynağı problem değil, büyük ölçüde NN parametrizasyonudur.
- **Fiber alanının düzgünlüğünde NN daha iyi** (~%40 daha düşük pürüzlülük). Fiber yerleştirme (AFP) üretiminde açı değişim hızı sınırlı olduğu için bu pratik bir avantajdır. NN ayrıca ek bir projeksiyon olmadan neredeyse ikili tasarım verir ve 7 kat daha az değişken kullanır.
- **Fiber–asal gerilme hizalanması** iki yöntemde de iyi: NN 0.5–1.1°, klasik 0.8–2.0°.
- **σ'nın rolü.** §6.6'da σ = 1–2 ile NN'nin CFRP medyanı 49.1–50.0'dı; bu bile klasik referanstan (46.0) ~%7 kötü. Fark yalnızca σ seçiminden gelmiyor.

**Sonuç.** Tek bir problemi çözmek için NN yeniden parametrizasyonu bu çalışmada klasik yöntemden daha iyi bir optimum **bulmuyor**; daha düzgün bir fiber alanı veriyor ama daha kötü ve daha tohum-bağımlı bir compliance'a varıyor. Klasik referansın kendisi de basit (Heaviside projeksiyonu yok, MMA yerine Adam); daha güçlü klasik yöntemler farkı büyük olasılıkla artırır.

### 6.8 Genelleme: eğitim/test ayrımı olan gerçek bir öğrenme görevi

§6.1'de belirtildiği gibi, tek bir problemi çözen ağ bir şey "öğrenmez". Bu yüzden ağın gerçekten öğrenme yaptığı bir görev eklendi: **tek ağ, yük yönüne göre değişen bir tasarım ailesini öğrenir** ve eğitimde hiç görmediği yük açılarında tasarım üretir (amortize optimizasyon).

**Kurulum (`cfao/conditional.py`).**
- Yük, braketin ucunda yönü φ olan 100 N'luk kuvvettir: f ∝ (sin φ, −cos φ), φ = 0 orijinal problem (test: bit düzeyinde aynı yük).
- **Eğitim açıları** −45°, −15°, 15°, 45°; **test açıları** −30°, 0°, 30° (eğitimde hiç kullanılmaz). CFRP, sürekli θ.
- Kayıp: dört eğitim açısındaki c_φ/c_φ0 ortalaması; her açıda kütle projeksiyonla tam M*. 600 iterasyon.
- Referans: her açı için ayrı (koşulsuz) NN optimizasyonu (7 koşu). Ek kıyas: test açısında, en yakın eğitim açısının ayrı tasarımını kullanmak.
- Raporlanan c'ler yine keskin tasarımın NN'siz analizinden gelir.

**Mimari ve model seçimi.** Üç sürüm eğitildi. Raporlanan sürüm **yalnızca eğitim kaybına göre** seçildi; test açıları seçime karışmadı.

| sürüm | φ ağa nasıl giriyor | eğitim kaybı | tasarım φ ile değişiyor mu?** | c / c_ayrı, eğitim | c / c_ayrı, **test** |
|---|---|---|---|---|---|
| v1 | yalnız ek girdi [φ̂, sin πφ̂, cos πφ̂] | 0.281 | hayır (≤ %1) | 1.05–1.55 | 1.00 / 1.06 / 1.10 |
| **v2, σ_φ = 0.25** | ayrıca Fourier fazında: sin 2π(xB + φ̂b) | **0.240** | **evet (%6–21)** | **0.97–0.99** (−45°: 1.35) | **1.00 / 1.05 / 1.18** |
| v2, σ_φ = 0.5 | aynı, φ'de daha yüksek frekans | 0.248 | evet (%13–23) | 1.00–1.10 (−45°: 1.38) | 1.52 / 1.99 / 2.18 |

*\*\*φ = 0 tasarımından farklı eleman oranı.*

![Şekil K](../experiments/results/analiz/K_genelleme.png)

*Şekil K. Üst sol: c(φ). Üst orta: c(tek ağ)/c(ayrı optimizasyon). Üst sağ: tasarımın açıya uyumu. Alt: seçilen sürümün (v2, σ_φ = 0.25) görülmemiş açılardaki tasarımları; ok yük yönü.*

**Bulgular.**
- **v1 eksik öğreniyor (underfitting).** φ ağa yalnızca 131 girdiden 3'ü olarak girince ağ onu neredeyse yok sayıp tüm açılar için tek bir "uzlaşma" tasarımı üretiyor (elemanların ≤ %1'i değişiyor, açılar ≤ 2.3°). Test açılarındaki iyi görünen oranlar bundandır, gerçek uyumdan değil.
- **v2 (σ_φ = 0.25) uyum sağlıyor ve genelleşiyor.** Eğitim açılarında ayrı optimizasyon kadar iyi (0.97–0.99; −45° hariç), görülmemiş açılarda %0–18 geride: bu, ölçülmüş bir **genelleme açığıdır**. Uyum gerçek: φ = 0 tasarımını ±45°'de kullanmak c'yi 63–84'e çıkarır, ağın kendi tasarımları 30–49 verir.
- **σ_φ = 0.5 ezberliyor (overfitting).** Eğitim açılarında iyi, test açılarında 1.5–2.2 kat kötü ve fiber hizalanması 9°'ye bozuluyor (diğer sürümlerde 1–3°). φ yönündeki frekans, model karmaşıklığı gibi davranıyor; §6.6'daki σ'nın uzaydaki rolünün φ'deki karşılığı.
- **Sınırlar.**
  - Görülmemiş açılarda v2, en yakın eğitim açısının ayrı tasarımını kullanmaktan belirgin şekilde iyi değil (65.2 / 65.5 / 48.9'a karşı 63.1 / 65.8 / 47.8).
  - −45°'de eğitim açısında bile %35 geride: tek ağın kapasitesi tüm aileyi eşit iyi temsil etmiyor.
  - Ayrı optimizasyonların kendisi de tohum gürültüsü taşıyor (§6.4); oranların ±%10'u bu gürültü içinde.
  - Tek tohum, tek malzeme, tek parametre (yük açısı).
- **Asıl kazanç hız.** Eğitim (4 açı, 600 iterasyon) 1156 s sürdü; sonrasında herhangi bir φ için tasarım tek bir ileri geçiştir (< 1 s), ayrı optimizasyon ise açı başına 3–7 dakika (7 açı toplam 1764 s). Çok sayıda yük durumu için tasarım gerektiğinde amortize yaklaşım anlamlı hale gelir.

## 7. Tartışma ve sınırlamalar

### 7.1 Gerilme tekilliği: S değerleri mesh'ten bağımsız değil

![Şekil I](../experiments/results/analiz/I_mesh_tekillik.png)

*Şekil I. Aynı keskin tasarım, her eleman f × f alt elemana bölünerek (f = 1, 2, 4) yeniden analiz edildi. Geometri ve yük (aynı 5 mm'lik kenar parçası) değişmez.*

| tasarım | h [mm] | c [N·mm] | max S (kısıt bölgesi) | iç köşe S (r < 10 mm) | köşe ve yük bölgesi dışı max S |
|---|---|---|---|---|---|
| CFRP sürekli, compliance-only | 1 / 0.5 / 0.25 | 61.09 / 61.98 / 62.41 | 1.20 / 1.57 / 2.00 | 1.16 / 1.43 / 2.00 | 1.20 / 1.57 / 1.99 |
| CFRP sürekli + Tsai-Wu (kısıt merkezde) | 1 / 0.5 / 0.25 | 73.70 / 74.69 / 75.16 | 0.97 / 1.39 / 2.00 | 0.97 / 1.39 / 2.00 | 0.82 / 1.04 / 1.28 |
| CFRP sürekli + Tsai-Wu (kısıt Gauss'ta) | 1 / 0.5 / 0.25 | 102.92 / 105.70 / 107.06 | 0.63 / 1.02 / 1.71 | 0.63 / 1.02 / 1.71 | 0.59 / 0.89 / 1.40 |

*S: 2×2 Gauss noktalarının en büyüğü, SF'siz. Kısıt sınırı S = 1/SF = 0.67.*

- **Compliance yakınsıyor.** Ardışık farklar 0.89 → 0.43 (oran ≈ 2), yani O(h) yakınsama; Richardson tahmini c(h → 0) ≈ 62.8 (CFRP compliance-only). Tekillik içeren problemde enerji normunun yakınsama hızı düşer; O(h) bununla tutarlıdır.
- **S yakınsamıyor.** İç köşede S her yarılamada 1.2–1.7 kat artıyor. Lineer elastisitede 270°'lik iç köşede gerilme r^(λ−1) ile tekildir. İzotropik malzeme için λ ≈ 0.545 (Williams, 1952); bu, her yarılamada 2^0.455 ≈ 1.37 kat artış öngörür. Ortotropik üs farklıdır ama gözlenen artış aynı mertebededir.
- **Köşe dışında da büyüyor** (Gauss kısıtlı tasarım: 0.59 → 0.89 → 1.40). Voksel mesh'te sınırlar 1 mm'lik basamaklardır ve her basamak küçük bir iç köşedir; ince mesh'e taşınınca basamaklar korunur, tekillikler çözünür.
- **Sonuç:** Gauss kısıtlı CFRP tasarımı için bile "sağlandı" ifadesi yalnızca h = 1 mm'lik değerlendirme ölçeği için geçerlidir (h = 0.5 mm'de S = 1.02 > 0.67). Sonlu bir mesh'te okunan gerilme, eleman boyutu mertebesinde bir mesafede ortalanmış gerilmeye karşılık gelir; bu, Kritik Mesafe Teorisi'ndeki (Taylor, 2007) nokta yöntemine benzer bir düzenlileştirmedir. Ancak bu uzunluk malzemeden değil mesh'ten gelir. Mühendislik açısından doğru yol:
  1. iç köşeyi geometrik olarak yuvarlamak (pasif bölgeye yarıçap),
  2. gerilmeyi malzemeye bağlı bir kritik mesafede değerlendirmek,
  3. sınırı düzgünleştiren bir son işlem (ör. seviye kümesi) ile final tasarımı yeniden analiz etmek.

  Bunlar bu çalışmanın kapsamı dışında kaldı. Tasarımlar arası karşılaştırma (aynı h) anlamlıdır; mutlak "kırılmaz" iddiası değildir.

### 7.2 Tsai-Wu: başarısız durumlar

- **GFRP (iki mod).** Compliance-only tasarımda bile S = 3.3 > 1 (SF'siz kırılıyor; Gauss okuması). Merkez okumalı kısıt gerçek S'yi yalnızca %4 azalttı; topoloji dağıldı. Gauss okumalı kısıtla yeniden koşu ~370. iterasyonda kararsızlaşıp çöktü (§5.4).
  - **Bu, "GFRP bu kütlede yetersiz" sonucuna kanıt değildir.** Yalnızca yöntemin, başlangıcı uygunsuz bölgede olan bu problemde uygun noktaya ulaşamadığını gösterir.
  - Muhtemel nedenler: (1) kısıt it 150'de açıldığında topoloji büyük ölçüde oturmuş oluyor; (2) GFRP'nin enine çekme mukavemeti düşük ve açı değişimleri S'yi hızlı değiştiriyor; (3) §7.1'deki tekillik, kısıtı kritik noktada her tasarım için zorlaştırıyor; (4) kısıt çok ihlal edilmişken AL çarpanı büyüyor ve tek bir adım tasarımı çökertebiliyor (Gauss kısıtlı GFRP koşusu).
  - Denenmesi gerekenler: önce bir uygunluk (feasibility) aşaması, daha yüksek M* ile başlangıç, köşe yuvarlatma.
- **Ayrık mod.** Ayrıntılar §5.5'te. Kök neden düşük T'deki süreksizlik; iki aşamalı yöntem yaklaştırdı ama sağlamadı ve sonuçlar 10⁻¹⁶ bozulmalarına karşı kararsız (§6.4).

### 7.3 Model sınırlamaları

- **Yalnızca membran davranışı.** Düzlem dışı yük, eğilme, **burkulma** ve katmanlar arası (delaminasyon) gerilme yok. 0.125–0.5 mm kalınlıkta, 100 mm boyutunda bir plakada basma bölgeleri gerçekte büyük olasılıkla burkulmayla kontrol edilir. Burada hesaplanan rijitlik ve mukavemet düzlem içi üst sınırlardır.
- Tsai-Wu ilk katman hasarıdır; ilerleyen hasar modellenmedi. F12 için −½√(F11 F22) varsayımı kullanıldı (SPEC §5).
- **Ankastre kenarın uçları** (0, 100) ve (40, 100) da tekil noktalardır (ankastre–serbest geçişi); kısıttan hariç tutulmadılar. Raporlanan kritik noktaların hiçbiri orada değil.
- **İstatistik:** tohum sayısı 3. Aralıklar betimseldir; güven aralığı ya da anlamlılık testi iddiası yok.
- Kütle oranı 1/N_max'tan (0.25) büyükse en az bir tam katman her yere sığar; optimizör boşluk açmak yerine kalınlık dağıtır (Gün 3, mf = 0.4 → boşluk oranı 0). Topoloji görebilmek için mf = 0.2 seçildi.

### 7.4 Veri notu

CFRP yoğunluğu Kaw Tablo 2.1'deki 1590 kg/m³'tür. İlk koşular 1600 kg/m³ ile yapılmıştı. M* CFRP yoğunluğuyla tanımlandığı için CFRP problemi matematiksel olarak değişmez, ama §6.4'teki yuvarlama hassasiyeti nedeniyle sonuçlar %1–2 değişti. Tutarlılık için **tüm koşular** (iki malzeme, 50 koşu: Gün 4, Gün 6, Gün 7 denemeleri, iki aşamalı yöntem, σ ablasyonu) 1590 kg/m³ ile yeniden üretildi; rapordaki her sayı bu koşulardandır.

### 7.5 Teorik açıdan açık sorular

Bu bölüm, çalışmanın matematiksel olarak kanıtlamadığı ya da yalnızca sayısal olarak gösterdiği noktaları toplar.

1. **Varlık ve düzenlileştirme.** Filtresiz SIMP compliance minimizasyonunun sürekli ortamda çözümü genelde yoktur: daha ince mikroyapılar her zaman daha iyidir ve mesh inceldikçe sonuç değişir. Burada çözüm, NN parametrizasyonunun sonlu boyutlu ve Fourier ölçeğiyle sınırlı olmasıyla düzenlileştirilir. Sonuç bu yüzden σ'ya bağlıdır (§6.6). Bulunan topoloji "problemin" değil "σ = 4 ile düzenlileştirilmiş problemin" çözümüdür.
2. **Konvekslik.** Ne açı alt problemi ne de NN parametrizasyonu konvekstir. Yerel optimumlar tohum yayılımında ve ayrık ≈ sürekli sonucunda açıkça görülür. Raporlanan hiçbir tasarım için global optimallik iddiası yok. Gösterilen tek optimalite koşulu, fiber–asal gerilme hizalanmasıdır (gereklilik koşulu).
3. **Gerilme kısıtının iyi tanımlılığı.** İç köşede ve basamaklı sınırlarda gerilme tekildir. Sürekli ortamda bu kısıt, malzemenin köşeye değdiği her tasarımda ihlal edilir. Sayısal olarak sağlanması değerlendirme ölçeğine (h) bağlıdır (§7.1).
4. **Kısıt fonksiyonunun durağanlığı.** Uyarlamalı P-norm normalizasyonu (α) her iterasyonda değişir; optimize edilen kısıt fonksiyonu sabit değildir. AL iç döngüsü (20 Adam adımı) kesin minimizasyon değildir. Yöntemin bir KKT noktasına yakınsadığı gösterilmedi; yalnızca kısıt sağlanıp sağlanmadığı kontrol edildi.
5. **Yük modellemesi.** 100 N, 6 düğüme eşit paylaştırıldı. Uniform çekiye karşılık gelen tutarlı düğüm yükleri uç düğümlere yarım pay verirdi. Fark yalnızca yük bölgesinin yakınını etkiler ve bu bölge kısıttan hariçtir; compliance'a etkisi ölçülmedi.
6. **Membran varsayımı.** 0.125–0.5 mm kalınlıkta düzlem içi basma bölgeleri gerçekte burkulur; burkulma kısıtı olmadan rijitlik optimumu yapısal olarak uygulanabilir değildir (§7.3).

## 8. Tekrar üretme

Gerekenler: `requirements.txt` (Python 3.14, torch 2.15 CPU, numpy, scipy, matplotlib, pytest). Koşu süreleri tek CPU'da koşu başına yaklaşık 2–9 dakikadır.

```
.venv\Scripts\python -m pytest                              # 141 test
.venv\Scripts\python experiments\day1_verification.py        # konsol kiriş yakınsaması
.venv\Scripts\python experiments\day2_adjoint_check.py       # Taylor testi
.venv\Scripts\python experiments\day3_benchmarks.py          # konsol/MBB
.venv\Scripts\python experiments\run_lbracket.py day4        # compliance-only, 8 koşu
.venv\Scripts\python experiments\run_lbracket.py day6        # Tsai-Wu + tohumlar
.venv\Scripts\python experiments\run_lbracket.py day7_frozen cfrp      # iki aşamalı ayrık TW
.venv\Scripts\python experiments\run_lbracket.py day7_discrete_tw cfrp 450 0.1 0.005 700   # ayrık TW denemesi
.venv\Scripts\python experiments\run_lbracket.py sigma 2 0              # σ ablasyonu (σ, tohum)
.venv\Scripts\python experiments\summarize.py                # docs/SONUCLAR.md
.venv\Scripts\python experiments\day7_figures.py             # Şekil 1, 4, 6
.venv\Scripts\python experiments\analiz.py                   # Şekil A–I, analiz.json
.venv\Scripts\python experiments\export_csv.py               # tüm çıktılar CSV
.venv\Scripts\python experiments\gauss_yeniden_analiz.py     # kayıtlı tasarımların Tsai-Wu'su Gauss noktalarında
.venv\Scripts\python experiments\run_tsaiwu_gauss.py cfrp    # kısıt Gauss'ta okunarak yeniden koşu (gfrp de)
.venv\Scripts\python experiments\run_karsilastirma.py dogrudan cfrp 0      # NN'siz referans (malzeme, tohum)
.venv\Scripts\python experiments\run_karsilastirma.py bireysel 30          # tek açı için ayrı NN koşusu
.venv\Scripts\python experiments\run_karsilastirma.py kosullu 0.25         # koşullu ağ (σ_φ; boş = v1)
.venv\Scripts\python experiments\analiz_karsilastirma.py     # Şekil J, K, karsilastirma.json
.venv\Scripts\python experiments\reproduce_check.py <dizin>  # bit düzeyinde tekrar üretim
```

- Raporlanan koşuların tüm ayarları `cfao/config.py` içindedir (`compliance_only_config`, `tsai_wu_config`, `frozen_angle_configs`, `direct_config`, `ConditionalConfig`, `conditional_reference_config`). `tests/test_config.py`, kayıtlı config'lerin bu fonksiyonlarla birebir aynı olduğunu kontrol eder.
- `experiments/results/day6/ozet_eski_kod.*` dosyaları Tsai-Wu uygulamasının son hâlinden önceki koşulardır; **raporda kullanılmadı.**
- CSV sütunlarının açıklaması `experiments/export_csv.py` başındadır.

## Kaynaklar

- Kaw, A. K. (2006). *Mechanics of Composite Materials*, 2. baskı. CRC Press.
- Tsai, S. W., Wu, E. M. (1971). A general theory of strength for anisotropic materials. *J. Composite Materials* 5, 58–80.
- Bendsøe, M. P., Sigmund, O. (2003). *Topology Optimization: Theory, Methods and Applications*. Springer.
- Stegmann, J., Lund, E. (2005). Discrete material optimization of general composite shell structures. *Int. J. Numer. Meth. Eng.* 62, 2009–2027.
- Bruggi, M. (2008). On an alternative approach to stress constraints relaxation in topology optimization. *Struct. Multidisc. Optim.* 36, 125–141.
- Bruns, T. E., Tortorelli, D. A. (2001). Topology optimization of non-linear elastic structures and compliant mechanisms. *Comput. Methods Appl. Mech. Eng.* 190, 3443–3459.
- Le, C., Norato, J., Bruns, T., Ha, C., Tortorelli, D. (2010). Stress-based topology optimization for continua. *Struct. Multidisc. Optim.* 41, 605–620.
- Pedersen, P. (1989). On optimal orientation of orthotropic materials. *Structural Optimization* 1, 101–106.
- Williams, M. L. (1952). Stress singularities resulting from various boundary conditions in angular corners of plates in extension. *J. Applied Mechanics* 19, 526–528.
- Taylor, D. (2007). *The Theory of Critical Distances*. Elsevier.
- Tancik, M. et al. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. *NeurIPS*.
- Chandrasekhar, A., Suresh, K. (2021). TOuNN: Topology optimization using neural networks. *Struct. Multidisc. Optim.* 63, 1135–1149.
