Parça, bir duvara bağlı L şeklinde bir taşıyıcı. Amaç, belirli bir ağırlıkla en az esneyen, yani en rijit tasarımı bulmak. Bunun için mühendislikte kullanılan sonlu elemanlar hesabını sıfırdan kendim yazdım. Program hem malzemenin nereye konacağına hem de liflerin hangi yöne döneceğine karar veriyor. Sorun şu: yükün yönü ya da parçanın ağırlığı biraz değişince bütün hesabı baştan yapmak gerekiyor ve her seferinde yaklaşık bir dakika sürüyor.

Bu yüzden şunu denedim: Önce kendi yazdığım hesap programıyla 1000 farklı durum için en iyi tasarımları ürettim. Sonra bu örneklerle bir yapay sinir ağı eğittim. Amaç, ağın yeni bir durum için en iyi tasarımı hesap yapmadan, bir bakışta tahmin etmesiydi.

İlk deneme beklediğim gibi gitmedi. Ağ, parçanın ne kadar esneyeceğini çok iyi tahmin ediyordu ama çizdiği tasarımlar zayıftı. Bazılarında yükü taşıyan kollar kopuktu. Sebebi ilginçti: Birbirine çok benzeyen durumlar için bilgisayar bazen birbirinden oldukça farklı ama neredeyse eşit derecede iyi tasarımlar bulmuştu. Ağ bunların ortasını bulmaya çalışınca ikisine de benzemeyen, daha kötü bir şey çiziyordu.

Çözüm olarak ağa "örneklere benze" demek yerine "rijit ol" demeyi öğrettim. Eğitim sırasında ağın her çizdiği tasarım fiziksel olarak test ediliyor ve ağ bu sonuca göre kendini düzeltiyordu. Örnekler yine kullanıldı, ama artık bir başlangıç noktası ve yön göstericiydi. Sonuçta ağ, hiç görmediği durumlarda örnekleri üreten bilgisayar hesabıyla aynı düzeyde ya da biraz daha rijit tasarımlar çizdi: cam elyafta neredeyse her durumda biraz daha iyi, karbon fiberde yalnızca hafif ve ince tasarımlarda daha iyi, ağır tasarımlarda ise başa baş. Üstelik bir dakika yerine 5 milisaniyede. Bunun bir hesap hatası olmadığından emin olmak için tasarımları 16 kat daha sık bir hesap ızgarasında yeniden hesapladım; sonuç değişmedi.

Malzeme tarafında da net bir tablo çıktı. Aynı ağırlıkta cam elyaf parça, karbon fiberden yaklaşık 4.8 kat daha kolay esniyor. Karbon fiberde liflerin yönü çok daha kritik: liflerin 10 derece kadar yanlış dönmesi karbon fiberde esnemeye karşı direncin beşte birini götürürken, cam elyafta neredeyse fark etmiyor.

Bu çalışma tek bir parça şekliyle ve iki boyutlu bir modelle sınırlı, kırılma da hesaba katılmadı. Ağın tasarımları bulunabilecek en iyi tasarım değil; yalnızca örnekleri üreten hesapla kıyaslandı. Ayrıntılar, kod ve rapor ilk yorumda.

#kompozit #makineöğrenmesi #mühendislik #karbonfiber #yapayzeka
