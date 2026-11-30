Kompozit braket projemin ikinci aşaması: kendi FEA verimle makine öğrenmesi. Karbon fiber ve cam elyafı yine karşılaştırdım.

İlk aşamada sonlu elemanlar çözücüsünü sıfırdan yazmış, L-braketin şeklini ve fiber yönlerini birlikte optimize etmiştim. Ama her yeni yük durumu için optimizasyon baştan koşuyor ve yaklaşık 1 dakika sürüyor.

Bu kez sorduğum soru şuydu: yük yönü, kütle ve malzeme verildiğinde, optimizasyon yapmadan optimum tasarımı bir sinir ağı tahmin edebilir mi?

🔹 Veri: Kendi çözücümle 1000 farklı problem için optimum tasarım ürettim (~16 CPU-saat).
🔹 İlk deneme başarısız oldu. Klasik yöntemle (MSE) eğitilen ağ, rijitliği %1.5 hatayla tahmin etti. Ama ürettiği tasarımlar optimumdan %14 daha esnekti, bazıları 4 kat. "En yakın örneği kopyala" gibi öğrenmesiz bir yöntem bile daha iyiydi. Sebebi: veride neredeyse aynı problemler farklı yerel optimumlara gidiyor, ağ da bunların ortalamasını öğreniyor.
🔹 Çözüm: Diferansiyellenebilir FEA'yı doğrudan kayıp fonksiyonuna koydum. Ağ, veriyi taklit etmek yerine "rijit ol" diye eğitildi.
🔹 Sonuç: Hiç görmediği 100 problemde ağın tasarımları, veri setini üreten optimizasyondan medyan %2.4 daha rijit. Tasarım 1 dakika yerine 5 ms'de çıkıyor. Bunun sayısal bir artefakt olmadığını görmek için tasarımları 16 kat daha fazla elemanlı (200×200) bir mesh'te yeniden analiz ettim; sonuç değişmedi.

Karbon fiber ve cam elyaf karşılaştırması:
• Aynı kütlede cam elyaf braket ~4.8 kat daha esnek. Bu değer, kuramsal "tamamen fiber yönlü" (5.3) ve "quasi-izotropik laminat" (4.2) sınırlarının arasında.
• Fiber yönü optimizasyonu karbon fiberde çok daha önemli. ~10°'lik bir açı hatası karbon fiberde rijitliğin %19'una, cam elyafta %2'sine mal oluyor.

Sınırlar: tek geometri, 2B model, kırılma kısıtı yok. "Optimizasyonu geçmek" global optimumu bulmak demek değil. Hepsi raporda yazıyor.

Kod, testler ve rapor ilk yorumda.

#kompozit #topolojioptimizasyonu #makineöğrenmesi #sonluelemanlar #FEA #PyTorch #mühendislik
