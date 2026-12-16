# Model sonuçları

Bu dosya `python -m soundscape.models.train` (ve CNN deneyi için `python -m soundscape.models.cnn`) tarafından üretilir; elle düzenlemeyin.

## Veri bölme

79 farklı kayıt yerinden 1521 kayıt: eğitim **1090**, doğrulama **210**, test **221**. Aynı yerde yapılmış kayıtlar her zaman aynı bölümde; böylece model test sırasında daha önce "duyduğu" bir yeri tanıyarak yüksek puan alamaz.

## Modellerin karşılaştırılması (doğrulama verisi)

| Model | Çapraz doğrulama makro F1 | Doğrulama makro F1 | Doğrulama doğruluğu |
|---|---|---|---|
| SVM (seçildi) | 0,83 | 0,79 | %83,3 |
| Random Forest | 0,84 | 0,72 | %80,5 |
| CNN, Log-Mel (deney) | – | 0,77 | %89,0 |

Kazanan, doğrulama makro F1 değeri en yüksek olan model: **SVM**. Makro F1, her ortamın başarısını eşit ağırlıkla ortalar; örneği az olan ortamlardaki hatalar da sonuca yansır.

## Test sonucu: SVM

Model, eğitim + doğrulama verisiyle yeniden eğitildi ve hiç görmediği 221 test kaydında **bir kez** denendi: doğruluk **%93,2**, makro F1 **0,89**.

| Ortam | Kesinlik | Duyarlılık | F1 | Test kaydı |
|---|---|---|---|---|
| Şehir merkezi / cadde | %100 | %97 | 0,99 | 36 |
| Orman / doğa | %100 | %98 | 0,99 | 113 |
| Ofis | %68 | %90 | 0,78 | 21 |
| Ev | %86 | %79 | 0,83 | 39 |
| Metro istasyonu | %91 | %83 | 0,87 | 12 |

Kesinlik: model bu ortamı dediğinde ne kadar haklı. Duyarlılık: bu ortamdaki kayıtların ne kadarını buldu.

![Karışıklık matrisi](karisiklik_matrisi.png)

Satırlar gerçek ortamı, sütunlar modelin tahminini gösterir; köşegen doğru tahminlerdir.

## CNN deneyi (Log-Mel spektrogram)

Aynı bölmeyle, spektrogram görüntüsünden doğrudan öğrenen küçük bir evrişimli sinir ağı (CNN) da eğitildi (28 tur, en iyi tur 16). Test sonucu: doğruluk **%91,0**, makro F1 **0,83** (SVM: %93,2 ve 0,89).

| Ortam | CNN F1 | SVM F1 |
|---|---|---|
| Şehir merkezi / cadde | 1,00 | 0,99 |
| Orman / doğa | 0,97 | 0,99 |
| Ofis | 0,83 | 0,78 |
| Ev | 0,77 | 0,83 |
| Metro istasyonu | 0,59 | 0,87 |

Bu veri boyutunda CNN, elle tasarlanmış özelliklerle çalışan SVM modelini geçemedi. Derin ağlar genellikle çok daha fazla veriyle üstünlük kazanır; burada her ortam için yalnızca birkaç düzine farklı kayıt yeri var. Uygulama bu yüzden ve daha hafif olduğu için SVM kullanıyor. Not: CNN doğrulama verisini erken durdurma için kullandı; SVM ise eğitim + doğrulama verisiyle yeniden eğitildi.

![CNN karışıklık matrisi](cnn_karisiklik_matrisi.png)

## Düşük güven uyarısı

Önerilen eşikler: en yüksek olasılık **%80** altında ya da ilk iki ortamın farkı **10 puan** altında ise sonuç "belirsiz" sayılır. Eşikler, eğitim + doğrulama verisindeki 1300 kaydın çapraz doğrulama tahminlerinden seçildi (her kayıt, kendi kayıt yerini görmemiş bir modelle tahmin edildi): uyarı çıkmayan tahminlerin en az %95'i doğru olsun, ama olabildiğince az tahmin belirsiz sayılsın.

| | Çapraz doğrulama | Test |
|---|---|---|
| Uyarı çıkmayan tahminler | %76 | %88 |
| Bunların doğruluğu | %95,1 | %99,0 |
| Belirsiz sayılanların doğruluğu | %54,8 | %50,0 |

## Tanınmayan ses kontrolü

Model her kayda beş ortamdan birini söylemek zorundadır; eğitim kayıtlarının hiçbirine benzemeyen bir seste bu cevap anlamsız olur, ama olasılık yine yüksek çıkar. Bu yüzden kaydın en yakın eğitim kaydına uzaklığı ölçülür ve **21,1** sınırı aşılırsa uygulama ortam söylemez. Sınır, görülmemiş yerlerdeki gerçek kayıtların %95'i altında kalacak biçimde seçildi. Testte sınırı aşan kayıt oranı %0,0. Yukarıdaki test sütununda bu kayıtlar da belirsiz sayılır.

## Süre

10 saniyelik bir dosya için ortalama **0,19 sn**: dosyayı okuma, özellik çıkarma ve tahmin dahil (30 test dosyası). Yalnızca modelin tahmini kayıt başına 0,15 ms sürüyor; zamanın neredeyse tamamı sesi okuma ve özellik çıkarmada geçiyor.

## En emin olduğu yanlış tahminler

Dinleyip tartışmak için: model bu kayıtlarda yüksek olasılıkla yanıldı.

| Dosya | Gerçek | Tahmin | Güven |
|---|---|---|---|
| `b029_20_30.wav` | Ev | Ofis | %96 |
| `a099_250_260.wav` | Ofis | Ev | %92 |
| `b029_30_40.wav` | Ev | Ofis | %78 |
| `b029_90_100.wav` | Ev | Ofis | %72 |
| `b029_0_10.wav` | Ev | Ofis | %72 |
| `a099_260_270.wav` | Ofis | Ev | %71 |
| `b029_60_70.wav` | Ev | Ofis | %66 |
| `a005_100_110.wav` | Şehir merkezi / cadde | Metro istasyonu | %62 |
| `a097_100_110.wav` | Orman / doğa | Ev | %59 |
| `b029_220_230.wav` | Ev | Ofis | %56 |

Tam liste: [yanlis_tahminler.csv](yanlis_tahminler.csv)
