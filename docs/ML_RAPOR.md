# Kendi FEA Verimizle Makine Öğrenmesi: Kompozit L-Braket için Optimum Tasarım Tahmini

*CFRP (T300/5208) ve GFRP (E-cam/epoksi) karşılaştırması. Ana CFAO çalışmasının ([RAPOR.md](RAPOR.md)) devamı olan ayrı bir çalışma.*

Tablolardaki tüm compliance (c) değerleri, ağın ürettiği tasarımın **ikilenip hedef kütleye eşitlendikten sonra saf FEA ile** analiz edilmesinden gelir. Ağın kendi tahmini (log c başlığı) ayrıca ve ayrı adla raporlanır. Ham sonuçlar `experiments/results/ml/` altındadır (`test_sonuclari.csv`, `test_ozet.json`).

---

## 1. Özet

- **Veri.** Kendi FEA çözücümüzle (ana çalışmadaki Q4 ortotropik membran + adjoint) 1000 optimum L-braket tasarımı üretildi: rastgele yük açısı, kütle oranı ve malzeme (CFRP/GFRP); ≈ 15.7 CPU-saat.
- **Görev.** (φ, m, malzeme) → optimum katman ve fiber açısı alanları + compliance. Test: 100 görülmemiş örnek, her tahmin ikilenip **saf FEA** ile analiz edildi.
- **Compliance tahmini başarılı.** Ağın log c başlığı test kümesinde malzeme başına R² = 0.989–0.998, medyan hata %1.1–2.0. (İki malzeme birleştirilince R² = 0.999 çıkar; bu değer malzemeler arası ~5 katlık farktan şişer ve kullanılmamalıdır.) Tahmin 5 ms, bir optimizasyon 56 s.
- **Düz MSE ile tasarım tahmini başarısız.** MLP ve CNN'in tasarımları optimumdan medyan %14 daha esnek, en kötü durumda 4.5 kat. Öğrenmesiz "en yakın komşu" taban çizgisi (medyan 1.010) ikisinden de iyi. Sebep ölçüldü: veride neredeyse aynı girdiler farklı yerel optimumlara gidiyor (açı farkı 12–15°, IoU 0.73–0.83). MSE ise bu optimumların ortalamasını öğreniyor.
- **Fizik kayıplı ince ayar sorunu çözdü.** Diferansiyellenebilir FEA kaybın içine konarak CNN, verideki tasarımları kopyalamak yerine doğrudan rijitlik için eğitildi. Test kümesinde medyan c / c_opt = **0.976** (CFRP 0.988, GFRP 0.961), en kötü 1.061. Ağ, örneklerin %79'unda veri setini üreten optimizer'dan, %86'sında en yakın komşudan **daha rijit** tasarım üretti (Wilcoxon p ≈ 10⁻¹⁵, medyan için %95 bootstrap aralığı [0.966, 0.984]).
- **Artefakt değil.** Tasarımlar 100×100 ve 200×200 mesh'e inceltilip yeniden analiz edildi. Medyan oran 0.976 → 0.975 → 0.975, değişmedi (§7.3).
- **CFRP – GFRP.**
  - Aynı kütlede GFRP 4.4–4.9 kat esnek. Değer, kuramsal "tam fiber yönlü" (5.31) ve "quasi-izotropik" (4.16) sınırları arasında.
  - Fiber yönü optimizasyonunun QI'ye göre kazancı CFRP'de 2.28×, GFRP'de 1.87×.
  - Aynı açı hatası CFRP'de çok daha pahalı: MSE modelinde tek başına açı hatası CFRP'de %19, GFRP'de %2.4 rijitlik kaybı.
  - Öğrenme de malzemeye göre değişiyor: fizik ayarlı model GFRP'de optimizer'ı %95, CFRP'de %66 oranında geçti.

## 2. Soru

Ana çalışmada sinir ağı bir **regresyon modeli değildi**: her problem için baştan optimize edilen bir tasarım parametrizasyonuydu (TOuNN). Bu çalışmada gerçek, gözetimli bir öğrenme problemi kuruldu:

> Problem parametreleri (yük açısı φ, kütle oranı m, malzeme) verildiğinde, optimizasyon çalıştırmadan optimum tasarımı (katman varlığı ρ_k ve fiber açısı θ_k alanları) ve rijitliğini tahmin edebilir miyiz? Bu, CFRP ve GFRP için ne kadar farklıdır?

## 3. Veri seti: kendi FEA çözücümüzle 1000 optimum tasarım

| | |
|---|---|
| Geometri | 100 × 100 mm L-braket, 60 × 60 mm kesik (pasif) bölge; dikey kolun üst kenarı ankastre; yatay kolun sağ ucunda en üstteki 3 düğüme eşit dağıtılmış 100 N yük, yönü f ∝ (sin φ, −cos φ) (φ = 0: aşağı) |
| Mesh | 50 × 50 Q4 ortotropik membran elemanı (2500 eleman, 1600'ü aktif) |
| Laminat | N_max = 4 katman × 0.125 mm; katman başına ρ_k ∈ [0, 1] (ρ_1 ≥ … ≥ ρ_4) ve sürekli fiber açısı θ_k |
| Girdi örnekleme | φ ~ U(−60°, 60°), m ~ U(0.15, 0.30), malzeme ~ {CFRP, GFRP} eşit olasılık; örnek başına bağımsız tohum (`DatasetConfig`, `dataset_sample`) |
| Optimizasyon | Ana çalışmanın NN'siz klasik yöntemi (`cfao/direct.py`): eleman başına değişken + yoğunluk filtresi (r = 5 mm) + Heaviside projeksiyonu (β: 1 → 16), Adam, 300 iterasyon, kütle artırılmış Lagrange ile |
| Etiket | Gri ρ_k, (cos 2θ_k, sin 2θ_k), keskinleştirilmiş tasarımın saf FEA compliance'ı |
| Boyut ve maliyet | 1000 örnek (CFRP 476, GFRP 524); örnek başına medyan 56 s, toplam ≈ 15.7 CPU-saat (`experiments/veri_uret.py`) |
| Bölme | %80 eğitim / %10 doğrulama / %10 test (sabit tohum). **Test kümesi eğitimde ve model seçiminde hiç kullanılmadı.** Test: 56 CFRP + 44 GFRP |

Sabit kütle: M* = m · (CFRP yoğunluğuyla tam dolu aktif alan kütlesi), iki malzemede aynı. GFRP daha yoğun olduğu için aynı kütlede daha az hacim alır (ana çalışmadaki tanım).

**Veri doğrulaması.** Kayıtlı örnekler FEA ile yeniden analiz edildi; c değerleri kaydedilenlerle eşleşiyor. Kalan küçük fark yalnızca kütle eşleme protokolünden geliyor (§4.3): test örneklerinde medyan c_kayıtlı / c_yeniden = 0.997.

## 4. Yöntem

### 4.1 Modeller (`cfao/surrogate.py`)

Girdi u = [φ/60°, kütle oranı (−1…1'e ölçekli), malzeme (CFRP = −1, GFRP = +1)].
Çıktı: 4 katman ρ_k (kümülatif sigmoid: ρ_k = Π_{j≤k} σ(z_j), böylece ρ_1 ≥ ρ_2 ≥ … yapı gereği sağlanır, pasif bölgede 0), her katman için (cos 2θ_k, sin 2θ_k) ve log c.

- **MLP:** 3 → 256 → 256 → 12 × 50 × 50 alan + log c (7.8 M parametre).
- **CNN:** 3 → 128 → 7 × 7 × 128 öznitelik haritası → 3 ters evrişim bloğu (14 → 28 → 56) → 50 × 50'ye yeniden örnekleme (1.0 M parametre). Evrişim, komşu elemanların benzer olmasını mimari bir ön bilgi olarak getirir.

Açı 2θ ile temsil edilir, çünkü fiber yönü θ ve θ + 180° fiziksel olarak aynıdır; (cos 2θ, sin 2θ) bu simetriye uygun ve süreklidir.

### 4.2 Aşama 1: denetimli (MSE) eğitim

Kayıp = MSE(ρ) + 0.5 · ρ-ağırlıklı MSE(cos 2θ, sin 2θ) + 0.1 · MSE(standartlaştırılmış log c).
Açı hatası ρ ile ağırlıklandırılır: malzeme olmayan yerde açının önemi yoktur.
Adam (lr 10⁻³), mini-batch 32, doğrulama kaybıyla erken durdurma (sabır 60 epoch), en iyi doğrulama ağırlıkları geri yüklenir.

### 4.3 Değerlendirme protokolü (tüm yöntemler için aynı)

1. Tahmin edilen gri ρ, **kütlesi M*'ı aşmayan en büyük kütleli** ikili tasarıma eşiklenir. Eşik ikiye bölme ile bulunur; kütle farkı ≤ %0.1.
2. (cos 2θ, sin 2θ) birim çembere normalize edilir.
3. İkili tasarım p = 1 ile saf FEA'da analiz edilir → c.
4. Referans c_opt: veri setindeki FEA optimumu **aynı protokolle** yeniden analiz edilir.

Raporlanan oran **c / c_opt**: 1 = optimum kadar rijit, 1.15 = %15 daha esnek.

**Taban çizgisi: en yakın komşu.** Öğrenme içermez. Eğitim kümesinde aynı malzemeli ve (φ, m) uzayında en yakın örneğin tasarımı aynen kullanılır. Bir ML modeli bunu geçemiyorsa veriden "genelleme" yapmıyor, ezberden kötü bir şey yapıyor demektir.

**Hata ayrıştırması.** Hatanın kaynağını ayırmak için:
- tahmini ρ + gerçek θ → yalnızca topoloji hatasının bedeli,
- gerçek ρ + tahmini θ → yalnızca açı hatasının bedeli.

## 5. Veri setinin içsel belirsizliği

Her örnek, aynı malzemeli en yakın komşusuyla karşılaştırıldı (`data_ambiguity`):

| | Açı farkı (medyan) | Topoloji IoU (medyan) | En yakın %25'te açı farkı | En yakın %25'te IoU |
|---|---|---|---|---|
| CFRP | 14.6° | 0.76 | 14.9° | 0.73 |
| GFRP | 12.2° | 0.82 | 12.9° | 0.83 |

"En yakın %25", girdi mesafesi < 0.03 olan çiftlerdir: φ'de ≈ 1–2°, m'de ≈ 0.002 fark. **Girdiler yaklaştıkça tasarım farkı küçülmüyor.** Yani "girdi → optimum tasarım" eşlemesi veride tek değerli değil. Optimizer, çok yakın problemlerde farklı yerel optimumlara düşüyor. Bu, ana çalışmada gözlenen tohum yayılımıyla (%21–27) tutarlı.

Bunun iki sonucu var:
1. Hiçbir model ρ ve açı MSE'sini bu tabanın altına indiremez. MSE kaybındaki ~0.08 platosu buradan gelir.
2. MSE ile eğitilen bir model, birbirinden farklı optimumların **ortalamasını** öğrenir. Ortalama bir topoloji ikilenince yük yolu kopabilir (§6).

GFRP'deki daha az dağınıklık, malzemenin daha az anizotrop olmasıyla (E1/E2 = 4.7, CFRP'de 17.6) uyumlu. Açıya göre rijitlik manzarası daha yumuşak.

## 6. Sonuçlar: Aşama 1 (denetimli MSE)

Test kümesi, 100 görülmemiş örnek, saf FEA. Oran c / c_opt, medyan [en kötü]:

| Yöntem | CFRP (56) | GFRP (44) | Hepsi | ≤ %5 içinde |
|---|---|---|---|---|
| En yakın komşu (öğrenmesiz) | 1.009 [1.098] | 1.011 [1.053] | 1.010 | %96 |
| MLP (MSE) | 1.150 [4.23] | 1.046 [4.28] | 1.130 | %23 |
| CNN (MSE) | 1.150 [4.42] | 1.039 [4.48] | 1.142 | %25 |

| Ölçüt (test) | MLP | CNN |
|---|---|---|
| log c başlığı R², CFRP / GFRP | 0.989 / 0.997 | 0.994 / 0.995 |
| Medyan \|c_tahmin / c_opt − 1\|, CFRP / GFRP | %2.0 / %1.2 | %1.6 / %1.9 |
| Topoloji IoU (medyan) | 0.84 | 0.85 |
| Ortak dolu bölgede açı hatası (medyan) | 10.6° | 10.3° |
| Parametre / en iyi epoch / süre | 7.8 M / 227 / 23 dk | 1.0 M / 257 / 145 dk* |

\* CNN eğitimi MLP ve testlerle aynı anda koştu; süre bu yüzden şişkin.

R² malzeme başına verilir. İki malzeme tek havuzda birleştirilince (MLP 0.9991, CNN 0.9992) R² şişer: GFRP'nin esnekliği CFRP'nin ~5 katı olduğundan, yalnız malzemeyi ayırt etmek bile log c varyansının büyük kısmını açıklar.

**Yorum.**
1. **Rijitlik (bir skaler) neredeyse kusursuz öğreniliyor.** Farklı yerel optimumların c değerleri birbirine çok yakın olduğundan bu hedef tek değerli ve pürüzsüz.
2. **Tasarım alanı öğrenilemiyor.** Ağ, optimumların ortalamasını üretiyor. Medyan tasarım %15 (CFRP) daha esnek, bazı tasarımlarda ise yük yolu kopuyor ve c 3–4.5 katına çıkıyor (`test_ornekleri_cnn.png`).
3. **Hata ayrıştırması** (CNN, medyan kayıp):

| | CFRP | GFRP |
|---|---|---|
| Yalnız topoloji (tahmini ρ, gerçek θ) | %24.5 | %9.9 |
| Yalnız açı (gerçek ρ, tahmini θ) | %19.1 | %2.4 |
| İkisi birlikte | %15.0 | %3.9 |

Aynı ~10° açı hatası CFRP'de 8 kat daha pahalı. Bu, E1/E2 oranındaki farkın (17.6 ve 4.7) doğrudan sonucu (`hata_ayrisimi_cnn.png`). İlginç bir ayrıntı: "ikisi birlikte" satırı tek tek bileşenlerden daha iyi. Ağın kendi ρ'su ile kendi θ'sı birbirine, veri setindeki tasarımdan daha uyumlu.

**Sonuç:** Düz MSE regresyonu bu problemde "en yakın tasarımı kopyala" yaklaşımını geçemedi. Bunu gizlemek yerine nedenini ölçtük (§5) ve kaybı değiştirdik (§7).

## 7. Aşama 2: fizik kayıplı ince ayar

### 7.1 Fikir

MSE kaybı ağa "veri setindeki tasarıma benze" der. Oysa asıl istenen "rijit ol"dur. Ana çalışmanın FEA'sı PyTorch içinde diferansiyellenebilir olduğu için (adjoint `LinearSolve`, `gradcheck` ile doğrulanmış), compliance doğrudan eğitim kaybına konabilir:

L = (1/B) Σ_b c_p(ρ̂_b, θ̂_b) / c_opt,b + 0.1 · L_MSE(ρ, θ) + 0.1 · L_MSE(log c)

- **ρ̂:** Ağın ρ logitleri skaler bir η kaydırmasıyla **tam hedef kütleye** projekte edilir (ana çalışmanın `mass_projection` fonksiyonu; η ikiye bölmeyle bulunur, türevi örtük fonksiyon kuralıyla alınır). Kütle kısıtı için ceza katsayısı gerekmez.
- **c_p:** SIMP p = 3 ile cezalı compliance. Gri yoğunlukları cezalandırır, ağı ikili tasarıma iter.
- **θ̂:** (cos 2θ, sin 2θ) birim çembere normalize edilir.
- **c_opt,b:** Yalnızca ölçek içindir (farklı problemler eşit ağırlık alsın). Ağ c_opt'u geçebilir.
- **Küçük MSE terimi:** Başlangıçtaki iyi tasarım ailesinden uzaklaşmayı yavaşlatır ve log c başlığını korur.

**Uygulama.** MSE ile eğitilmiş CNN'den başlandı. Adam lr = 10⁻⁴, mini-batch 16, 30 epoch (`PhysicsTuneConfig`). Her epoch'ta 800 FEA çözümü ve 800 adjoint yapıldı; toplam 44 dk.

**Model seçimi gerçek ölçütle yapıldı:** her epoch sonunda doğrulama kümesindeki tasarımlar ikilenip saf FEA ile analiz edildi, medyan c / c_opt en düşük olan epoch seçildi. Test kümesi kullanılmadı.

**Gradyan doğrulaması.** Kütle projeksiyonu + SIMP + adjoint FEA zincirinin gradyanı 8×8 mesh'te `torch.autograd.gradcheck` ile doğrulandı (`test_physics_compliance_gradcheck_small_mesh`). Sonlu fark adımı 10⁻⁴ seçildi, çünkü η'nin ikiye bölme hassasiyeti (~10⁻¹⁵) adım 10⁻⁶'nın altına inince merkezi farkta 1/h ile büyüyen gürültü yaratıyor. Adım boyu çalışmasında analitik gradyan, h → 0'da sonlu farkın h² ile yakınsadığı değerle 8 hanede eşleşti.

### 7.2 Sonuçlar (test kümesi, saf FEA)

| | CFRP | GFRP | Hepsi |
|---|---|---|---|
| CNN (MSE) | 1.150 | 1.039 | 1.142 |
| **CNN (fizik ayarlı)** | **0.988** | **0.961** | **0.976** |
| En kötü örnek | 1.061 | 1.022 | 1.061 |
| Optimizer'dan daha rijit (c < c_opt) | %66 | %95 | %79 |
| En yakın komşudan daha rijit | %77 | %98 | %86 |
| log c başlığı R² / medyan hata | 0.996 / %1.5 | 0.998 / %1.1 | — / %1.4 |

- Fizik ayarlı model ile en yakın komşu arasındaki fark, eşleştirilmiş Wilcoxon testinde p ≈ 10⁻¹⁵ (n = 100).
- Fizik ayarlı modelin medyanı için %95 bootstrap aralığı [0.966, 0.984].
- Doğrulama eğrisi (`ogrenme_egrileri.png`, sağ) 30. epoch'ta hâlâ yavaşça iniyordu (0.967). İnce ayar tam yakınsamadı; daha uzun eğitim muhtemelen bir miktar daha kazandırır.

**Ağ nasıl optimizer'ı geçiyor?** Verideki her tasarım, tek bir problem için 300 iterasyonluk yerel bir aramanın sonucudur ve %21–27 tohum yayılımı olan bir manzarada bir yerel optimumdur. Fizik kaybıyla eğitilen tek ağ ise 800 problemi aynı ağırlıklarla çözmek zorundadır. Komşu problemlerin gradyanları ortak bir tasarım ailesine çekilir. Topolojideki dağınık kalın yamalar kaybolur ve çubuklar süreklileşir (`test_ornekleri_cnn_fizik.png`). Ana çalışmadaki "NN parametrizasyonu" ile benzer bir düzenlileştirme etkisi var, ama burada problemler arası paylaşım da ekleniyor.

Bu, ağın **veriden farklı** tasarımlar ürettiğini de gösteriyor:
- Gerçek tasarımla topoloji IoU'su 0.85'ten 0.76'ya düştü.
- Tahmini ρ'yu gerçek θ ile birleştirmek tasarımı %20 kötüleştiriyor (hata ayrıştırması, `hata_ayrisimi_cnn_fizik.png`).

Yani fizik ayarlı ağ, veri setinin optimumlarını taklit etmiyor. Kendi içinde tutarlı ve daha rijit bir ρ–θ çifti öğreniyor. Veri seti burada "hedef" değil, "iyi bir başlangıç noktası" görevi görüyor.

### 7.3 Mesh bağımsızlık testi

**Neden gerekli?** Veri setinin tasarımları yoğunluk filtresiyle (r = 5 mm) üretildi; ağın çıktısında filtre yok. Filtresiz Q4 tasarımları dama tahtası deseni veya tek düğümlü bağlantılar gibi **sayısal artefaktlarla** sahte rijitlik kazanabilir. Fizik kaybı da bu tür artefaktları sömürmeyi ödüllendirir.

**Test.** İkilenmiş her tasarım (optimum, CNN, en yakın komşu), her eleman 2×2 ve 4×4 alt elemana kopyalanarak inceltildi. Geometri ve kütle aynen korundu. Tasarımlar 100×100 ve 200×200 mesh'te yeniden analiz edildi. Yük aynı 4 mm'lik kenar parçasına uygulandı (`experiments/ml_ince_mesh.py`). Artefakt olsaydı oran mesh inceldikçe büyürdü.

Medyan c / c_opt:

| Mesh | CNN (fizik) | CNN (MSE) | En yakın komşu |
|---|---|---|---|
| 50 × 50 | 0.976 | 1.142 | 1.010 |
| 100 × 100 | 0.975 | 1.141 | 1.010 |
| 200 × 200 | 0.975 | 1.140 | 1.010 |

- Örnek bazında oran değişimi (200/50): medyan 0.997, aralık 0.981–1.015.
- 200 × 200'de fizik ayarlı CNN örneklerin %85'inde optimumdan daha rijit.
- Her iki tasarım ailesinin c'si incelmeyle ≈ %5 artıyor. Bu ayrıklaştırma hatası ikisini eşit etkiliyor.

Sonuç: kazanç mesh'e bağlı bir artefakt değil. Görsel kontrolde de dama tahtası ya da tek düğümlü bağlantı yok.

## 8. CFRP – GFRP karşılaştırması

### 8.1 Aynı kütlede rijitlik

Fizik ayarlı CNN ile φ ∈ [−60°, 60°] tarandı (m = 0.225, 25 nokta / malzeme). Her tasarım saf FEA ile analiz edildi (`tarama.csv`, `cfrp_gfrp.png`). Model eğrisi, yakın kütleli test optimumlarının üzerinden geçiyor.

**c_GFRP / c_CFRP = 4.42–4.91 (medyan 4.82).** Bu oran basit sınırlarla kontrol edilebilir. Aynı kütlede GFRP katmanı, yoğunluk oranı kadar (1800/1590 = 1.13) daha ince olmalıdır. Buna göre:

| Durum | Beklenen c_GFRP / c_CFRP |
|---|---|
| Tüm malzeme fiber yönünde çalışırsa: (E1,C / E1,G) · 1.13 | 4.69 · 1.13 = **5.31** |
| Laminat quasi-izotropik olursa: (E_QI,C / E_QI,G) · 1.13 | (69.7 / 19.0) · 1.13 = **4.16** |
| **Model tasarımları (FEA)** | **4.42–4.91** |

Değer iki sınırın arasında: tasarımlar yükü büyük ölçüde, ama tamamen değil, fiber yönünde taşıyor. Oran φ ile hafifçe değişiyor (−55° … 50° arasında 4.76–4.91). Aralığın iki ucunda düşüyor (φ = −60°: 4.62; φ = 55°, 60°: 4.73, 4.42). Bu uçlar eğitim aralığının kenarı olduğundan oradaki değerler daha az güvenilir; nedeni ayrıca incelenmedi.

### 8.2 Fiber yönü optimizasyonunun değeri

Aynı topoloji ile karşılaştırma (test optimumları):

| | CFRP | GFRP |
|---|---|---|
| c_QI / c_opt | 2.28 | 1.87 |
| c_0° / c_opt | 11.35 | 3.36 |
| E1/E2 | 17.6 | 4.7 |

QI'ye göre kazanç CFRP'de belirgin biçimde büyük (2.28 ve 1.87). Ana çalışmada 100×100 mesh'te bu iki kazanç örtüşüyordu (1.76 ve 1.83). Fark muhtemelen bu veri setindeki daha büyük filtre yarıçapından ve farklı optimizerdan geliyor. Bu iki çalışma arasında karşılaştırılmamalı; burada iki malzeme aynı protokolle karşılaştırılıyor. Model taraması aynı resmi veriyor: QI / model medyanı CFRP'de 2.24, GFRP'de 1.90.

### 8.3 Öğrenmenin malzemeye bağımlılığı

| | CFRP | GFRP |
|---|---|---|
| Veri belirsizliği: komşu açı farkı / IoU | 14.6° / 0.76 | 12.2° / 0.82 |
| MSE CNN: yalnız açı hatasının bedeli | %19.1 | %2.4 |
| MSE CNN: medyan c / c_opt | 1.150 | 1.039 |
| Fizik CNN: medyan c / c_opt | 0.988 | 0.961 |
| Fizik CNN: optimizer'dan iyi olduğu örnek | %66 | %95 |

Tablonun her satırı aynı yöne işaret ediyor: **CFRP'yi öğrenmek daha zor.** Anizotropi yüksek olduğu için rijitlik açıya çok duyarlı. Bu yüzden hem veri daha dağınık, hem de aynı açı hatası daha pahalı. GFRP'de manzara daha yumuşak: ortalama bir açı alanı bile neredeyse optimum.

## 9. Sınırlar ve dürüst notlar

- **Tek geometri, tek mesh, 2B membran.** Ağ yalnızca bu L-braket ve bu yükleme ailesi için geçerli. Eğilme (B, D matrisleri) ve istifleme sırası yok.
- **B = 0 varsayımı.** Simetrik olmayan farklı açılı katmanlarda uzama–eğilme bağlaşımı düzlem içi rijitliği belirgin düşürür (ör. [0/90] CFRP'de %59.8). Model, her katmanı simetrik bir 2 × 0.0625 mm ince katman çifti olarak yorumlar; bu yorumda A ve kütle koddakiyle birebir aynı, B = 0'dır ve hiçbir sayı değişmez (ayrıntı: [RAPOR.md](RAPOR.md) §3.2). Simetrik olmayan üretimde rijitlik raporlanandan düşük olur.
- **Veri üretiminde erken durma (düzeltildi).** Veri üretilirken durma koşulu Heaviside β'nın son değerine (16) ulaşmasını beklemiyordu (`continuation_done` ile düzeltildi). 1000 örneğin 999'u β = 16'ya ulaştı; yalnızca #95 (doğrulama kümesinde, test değil) β = 8'de durdu. Test sonuçları bundan etkilenmez.
- **Eğitim ve test kütle eşlemesi farklı.** İnce ayar ρ'yu logit kaydırmasıyla, test protokolü gri ρ'yu eşikleyerek kütleye eşler. Fizik ayarlı CNN'in 100 test tasarımı iki yolla da ikilendi: aktif bölgede tasarımlar birebir aynı, c / c_opt farkı tüm örneklerde 0 (`ml_kutle_esleme.py`). Sebep: ağın çıktısı neredeyse ikili (incelenen dört örnekte gri eleman oranı %2–3).
- **Gerilme kısıtı yok.** Veri seti ve fizik kaybı yalnızca compliance içeriyor. Tsai-Wu ana çalışmada ayrıca incelendi; bu ağın tasarımlarının kırılma güvenliği değerlendirilmedi.
- **Optimizer'ı geçmek, "global optimumu bulmak" demek değil.** c_opt, veri setini üreten 300 iterasyonluk yerel optimizasyonun sonucu. Daha uzun koşturulan ya da farklı başlatılan bir optimizer ağı geçebilir. İddia edilen şu: bu veri setinin optimumlarından daha iyi tasarımlar, 5 ms'de ve görülmemiş problemlerde üretiliyor.
- **Fizik ince ayarı FEA çağırır.** Eğitim maliyeti: veri 15.7 CPU-saat + MSE eğitimi + 44 dk ince ayar. Ancak eğitimden sonra tahmin FEA'sızdır. Doğrulama için bir FEA çözümü 0.04 s sürer.
- **Doğrulama kümesi model seçiminde kullanıldı** (MSE'de erken durdurma, fizikte en iyi epoch). Bu yüzden tüm hükümler yalnızca test kümesinden verildi.
- **Tek tohum.** Bölme ve ağ başlatma tek tohumla yapıldı. Test kümesindeki 100 örneğin dağılımı (bootstrap aralığı) raporlandı, ama farklı bölmelerle tekrar yapılmadı.
- **İnterpolasyon aralığı.** φ ∈ [−60°, 60°] ve m ∈ [0.15, 0.30] dışında model denenmedi; aralık dışında güvenilmemeli.
- **İnce ayar tam yakınsamadı** (§7.2). MLP'ye fizik ince ayarı uygulanmadı; CNN'in evrişim ön bilgisi tercih edildi.

## 10. Yeniden üretim

```powershell
.venv\Scripts\python experiments\veri_uret.py 0 1000 10     # veri (~15.7 CPU-saat; var olanları atlar)
.venv\Scripts\python experiments\ml_egit.py mlp
.venv\Scripts\python experiments\ml_egit.py cnn
.venv\Scripts\python experiments\ml_fizik.py cnn            # fizik kayıplı ince ayar
.venv\Scripts\python experiments\ml_degerlendir.py          # test kümesi, saf FEA
.venv\Scripts\python experiments\ml_ince_mesh.py            # mesh bağımsızlık testi
.venv\Scripts\python experiments\ml_kutle_esleme.py          # eğitim/test kütle eşleme karşılaştırması
.venv\Scripts\python experiments\ml_grafikler.py
.venv\Scripts\python -m pytest tests\test_surrogate.py
```
