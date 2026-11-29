# SPEC — Matematiksel Formülasyon

Kompozit L-braket için eşzamanlı topoloji + fiber açısı optimizasyonu (CFAO), değişken katman sayısı, Tsai-Wu kısıtı, sinir ağı parametrizasyonu.

---

## 1. Geometri, mesh, sınır koşulları

- Alan: 100 × 100 (mm). Sağ üstten 60 × 60 bölge çıkarılır (pasif, ρ = 0 sabit).
  Sonuç: solda 40 mm genişliğinde dikey kol, altta 40 mm yüksekliğinde yatay kol.
- Mesh: yapısal Q4 grid (ör. 100 × 100 eleman, pasif elemanlar maskeli). Eleman boyutu h = 1 mm.
- BC: dikey kolun **üst kenarı** tamamen ankastre (u_x = u_y = 0).
- Yük: yatay kolun **sağ ucunda**, aşağı yönde. Nokta yük tekilliğini önlemek için birkaç düğüme dağıtılır (ör. üst sağ köşeye yakın 5–6 düğüm).
- Kalınlık: katman başına t_ply (ör. 0.125 mm); N_max potansiyel katman (ör. 4–8).
- Literatür referansı: L-braket, gerilme tabanlı topoloji optimizasyonunda standart benchmark (ör. Le et al., 2010, Struct. Multidisc. Optim.).

## 2. Tasarım değişkenleri

Her eleman e ve potansiyel katman k = 1…N_max için:
- **ρ_{e,k} ∈ [0,1]**: katman varlığı. Topolojiyi (tüm katmanlar 0 → boşluk) ve yerel katman sayısını (Σ_k ρ_{e,k}) birlikte temsil eder.
- **Sürekli mod**: (c, s) = (cos2θ, sin2θ), ||(c,s)|| = 1 normalizasyonu ile.
- **Ayrık mod (DMO)**: aday açılar θ_i ∈ {0°, 45°, −45°, 90°} için ağırlıklar w_{e,k,i}, Σ_i w = 1 (softmax).

Doğrudan değişken bunlar değil, sinir ağının ağırlıkları (Bölüm 6).

## 3. Malzeme modeli

### 3.1 Lamina (malzeme eksenleri)
Düzlem gerilme indirgenmiş rijitlik:
```
ν21 = ν12 E2/E1,  Δ = 1 − ν12 ν21
Q11 = E1/Δ,  Q22 = E2/Δ,  Q12 = ν12 E2/Δ,  Q66 = G12
```

### 3.2 Tsai-Pagano invaryantları
```
U1 = (3Q11 + 3Q22 + 2Q12 + 4Q66)/8
U2 = (Q11 − Q22)/2
U3 = (Q11 + Q22 − 2Q12 − 4Q66)/8
U4 = (Q11 + Q22 + 6Q12 − 4Q66)/8
U5 = (Q11 + Q22 − 2Q12 + 4Q66)/8
```
Dönmüş rijitlik (Voigt: [σx, σy, τxy], mühendislik kayma şekil değiştirmesi γxy):
```
Q̄11 = U1 + U2 cos2θ + U3 cos4θ
Q̄22 = U1 − U2 cos2θ + U3 cos4θ
Q̄12 = U4 − U3 cos4θ
Q̄66 = U5 − U3 cos4θ
Q̄16 = (U2/2) sin2θ + U3 sin4θ
Q̄26 = (U2/2) sin2θ − U3 sin4θ
```
NN (c, s) = (cos2θ, sin2θ) üretir; cos4θ = 2c² − 1, sin4θ = 2sc. Böylece periyodiklik problemi yok, fonksiyonlar pürüzsüz.

### 3.3 Malzeme verisi (Kaw, *Mechanics of Composite Materials* — kaynaktan teyit et)
| | T300/5208 CFRP | E-cam/epoksi GFRP |
|---|---|---|
| E1 (GPa) | 181 | 38.6 |
| E2 (GPa) | 10.3 | 8.27 |
| G12 (GPa) | 7.17 | 4.14 |
| ν12 | 0.28 | 0.26 |
| Xt / Xc (MPa) | 1500 / 1500 | 1062 / 610 |
| Yt / Yc (MPa) | 40 / 246 | 31 / 118 |
| S (MPa) | 68 | 72 |
| Yoğunluk (kg/m³) | 1590 | 1800 |

Kodda birimler: mm, N, MPa (GPa → ×1000).

## 4. FEA

### 4.1 Eleman rijitliği (Q4, düzlem gerilme, 2×2 Gauss)
Membran laminat rijitliği:
```
A_e = Σ_k t_ply · ρ_{e,k}^p · Q̄_{e,k}           (SIMP, p ≈ 3, continuation)
Q̄_{e,k} = Q̄(θ_{e,k})                             (sürekli mod)
Q̄_{e,k} = Σ_i w_{e,k,i}^p_w · Q̄(θ_i)            (ayrık mod, DMO)
K_e = ∫_Ωe Bᵀ A_e B dA
```
Hesap verimliliği için: K_e, A_e'nin 6 bağımsız bileşeninin lineer kombinasyonudur. 6 adet temel matris
K_e^(ij) = ∫ Bᵀ E^(ij) B dA (tüm elemanlar aynı boyutta, bir kez hesaplanır) önceden hesaplanır; K_e = Σ A_e^(ij) K_e^(ij). Tamamen vektörize.

Boşluk elemanları için tekilliği önlemek: A_e'ye küçük bir taban ekle (ρ_min = 1e−9 veya Q_min).

### 4.2 Montaj ve çözüm
- Standart COO montajı (iK, jK indeksleri bir kez oluşturulur).
- Sınır koşulları: serbest DOF'lara indirgeme.
- Compliance: c = fᵀu.

### 4.3 Adjoint (özel torch.autograd.Function)
Girdi: eleman rijitlikleri K_e (veya A_e bileşenleri), çıktı: u.
- forward: K u = f çöz (spsolve / splu), faktörizasyonu sakla.
- backward: gelen grad_u ile K λ = grad_u çöz (K simetrik). Sonra
  ∂L/∂K_e = −λ_e ⊗ u_e (eleman DOF'larında dış çarpım).
- Doğrulama: compliance için λ = u olmalı → ∂c/∂K_e = −u_e u_eᵀ. Bunu ayrıca test et.

## 5. Kırılma: Tsai-Wu

### 5.1 Katman gerilmeleri
Eleman merkezinde (ξ = η = 0) şekil değiştirme ε_e = B_0 u_e.
Katman gerilmesi (global): σ_{e,k} = Q̄_{e,k} ε_e. Malzeme eksenlerine dönüşüm: [σ1, σ2, τ12] = T(θ) σ.
(Alternatif ve daha temiz: önce şekil değiştirmeyi malzeme eksenine döndür, sonra Q ile çarp. Mühendislik kayması için Reuter matrisine dikkat.)

Ayrık modda: gerilme ağırlıklı olarak interpolasyon yapılır, σ = Σ_i w_i^{q_w} σ_i (her aday açı için ayrı hesaplanır).

### 5.2 Tsai-Wu indeksi
```
F1 = 1/Xt − 1/Xc,   F2 = 1/Yt − 1/Yc
F11 = 1/(Xt Xc),    F22 = 1/(Yt Yc),   F66 = 1/S²
F12 = −0.5 √(F11 F22)
FI = F1σ1 + F2σ2 + F11σ1² + F22σ2² + F66τ12² + 2F12σ1σ2
```
Not: Tsai-Wu gerilmeye göre homojen değildir (lineer + kuadratik). FI ≤ 1 kısıtı kullanılır. İsteğe bağlı olarak güç oranı (strength ratio) R ile çalışılabilir: a R² + b R − 1 = 0, a = kuadratik kısım, b = lineer kısım.

### 5.3 qp-relaxation ve toplama
Boşluklarda yapay olarak aktif kısıtları önlemek (gerilme tekilliği):
```
σ̃_{e,k} = ρ_{e,k}^q · σ_{e,k},    q < p (ör. q = 0.5 ... p'ye göre ayarla)
```
FI, σ̃ ile hesaplanır. Toplama (P-norm, P ≈ 8–12):
```
G_TW = ( Σ_{e,k ∈ aktif} max(FI_{e,k}, 0)^P )^{1/P} ≤ 1
```
Pozitifliği korumak için FI yerine güç oranı tabanlı bir ölçü kullanmak sayısal olarak daha sağlam olabilir; bunu Gün 5'te değerlendir.

## 6. Sinir ağı parametrizasyonu (TOuNN tarzı)

Girdi: eleman merkezi koordinatları (x, y), [−1, 1]'e normalize.
- Fourier özellikleri: γ(x) = [sin(2π Bx), cos(2π Bx)], B ~ N(0, σ²). σ uzunluk ölçeğini kontrol eder (filtre görevi görür).
- MLP: ör. 3–4 gizli katman × 64–128 nöron, aktivasyon LeakyReLU veya SiLU.
- Çıkış başlıkları:
  - **Katman varlığı**: N_max adet logit → s_k = sigmoid(·) → **ρ_k = ∏_{j≤k} s_j** (kümülatif çarpım).
    Bu, ρ_{k+1} ≤ ρ_k sıralamasını yapısal olarak garanti eder (havada kalan katman yok).
  - **Sürekli açı**: katman başına 2 çıkış → normalize → (cos2θ, sin2θ).
  - **Ayrık açı**: katman başına n_c logit → softmax(logit / T), T sıcaklığı azalır (continuation).
- Pasif bölge: ρ = 0 maskesi uygulanır (NN çıktısı ne olursa olsun).

Açı alanının pürüzsüzlüğü Fourier σ ile kontrol edilir; gerekirse ek bir açı-gradyanı cezası.

## 7. Optimizasyon problemi

```
min_W   c(W) = fᵀu
s.t.    M(W) = Σ_e Σ_k ρ_{e,k} · A_e · t_ply · ρ_malz ≤ M*      (sabit kütle)
        G_TW(W) ≤ 1                                              (Tsai-Wu)
        K(W) u = f
```
W = NN ağırlıkları.

Kayıp (augmented Lagrangian veya artan ceza):
```
L = c / c0 + α · (M/M* − 1)_+² + β · (G_TW − 1)_+²
```
Alternatif: kütle için eşitlik kısıtı, (M/M* − 1)². Augmented Lagrangian tercih edilir (λ_M, λ_TW güncellemeleri).

Optimizer: Adam (lr ~1e−3 … 1e−2). Continuation çizelgesi:
- p: 1 → 3 (ör. her 20–25 iterasyonda +0.5)
- ayrık mod sıcaklığı T: 1 → 0.05
- α, β: artan
Durma: Δc/c < 1e−4 birkaç iterasyon boyunca, kütle hatası < %1, iterasyon sınırı.

Kütle kısıtı malzemeden malzemeye: M* aynı tutulursa V* = M*/ρ_malz. GFRP daha az hacim alır.

## 8. Son işlem
1. ρ'yu eşikle (0.5) → ikili; ayrık modda argmax(w); sürekli modda θ olduğu gibi.
2. Keskin tasarımla **NN'siz saf FEA** çalıştır; c ve max FI'yı buradan raporla.
3. Grafikler: yerel katman sayısı haritası (Σ_k ρ_k), katman başına fiber yönü alanı (quiver / çizgi segmentleri), FI dağılımı, yakınsama eğrileri (c, M, G_TW).

## 9. Deneyler
1. CFRP, sürekli mod, compliance-only
2. CFRP, ayrık mod, compliance-only
3. GFRP, aynı ikisi
4. Referanslar: sabit 0° laminat (sadece topoloji) ve quasi-izotropik laminat, iki malzeme için
5. Tsai-Wu kısıtlı versiyonlar
6. Hipotez testi: c(0° sabit) / c(optimize θ) oranı CFRP ve GFRP için karşılaştır. Beklenti: CFRP'de kazanç daha büyük (E1/E2 ≈ 17.6 vs ≈ 4.7).

## 10. Doğrulama listesi (hoca için)
- [ ] Rijit cisim modları: BC'siz K'nin 3 sıfır özdeğeri var
- [ ] Patch test (sabit gerilme alanı tam olarak üretilir)
- [ ] Konsol kiriş: δ = PL³/(3 E1 I) ile karşılaştırma, mesh yakınsaması (θ = 0 ve θ = 90°)
- [ ] Q̄(θ) invaryant formülü ile klasik T⁻¹ Q T⁻ᵀ formülü eşleşir
- [ ] gradcheck: compliance, kütle, G_TW (küçük mesh, float64)
- [ ] Compliance adjoint'i: ∂c/∂K_e = −u_e u_eᵀ
- [ ] Final tasarımın NN'siz yeniden analizi
