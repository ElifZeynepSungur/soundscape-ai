# Teknik belge: ses işleme, veri ve adli inceleme

Sorumlu: 1. kişi (Ses İşleme ve Sistem Mimarisi).
`soundscape.data`, `soundscape.audio`, `soundscape.forensics` ve
`soundscape.engine` modüllerini anlatır. Uygulama ve PDF rapor 6. bölümdedir.

## 1. Veri hattı

```
Zenodo 400515 ──download──► data/raw/TUT-acoustic-scenes-2017-development/
               ──organize──► data/processed/<etiket>/*.wav + data/manifest.csv
               ──validate──► docs/dataset_report.md
               ──features_table──► data/features/features.npz  (2. kişiye teslim)
```

```powershell
python -m soundscape.data.download         # ~3,6 GB, kaldığı yerden devam eder
python -m soundscape.data.organize
python -m soundscape.data.validate
python -m soundscape.data.features_table
```

### İndirme (`data/download.py`)

Geliştirme veri seti, 15 ortamın hepsini karışık içeren on adet 1,07 GB'lık
zip dosyası olarak yayınlanıyor. İndirici 10,7 GB indirmek yerine şunu yapar:

1. bizim beş sınıfımızdaki 1560 kaydı listelemek için `meta.txt` dosyasını okur;
2. her uzak zip dosyasının yalnızca sonundaki **merkezî dizini** okur (HTTP
   bayt aralığı isteği); bu dizin her dosyanın zip içindeki konumunu verir;
3. yalnızca istenen dosyaların bayt aralıklarını indirir, komşu aralıkları tek
   istekte birleştirir ve 4 paralel bağlantı kullanır (Zenodo tek bağlantıyı
   yaklaşık 0,25 MB/sn ile sınırlıyor; 4 bağlantıyla yaklaşık 1,6 MB/sn'ye
   ulaşıldı);
4. her dosyayı açar ve diske yazmadan önce boyutunu ve **CRC-32** değerini
   zip dizinindeki değerle karşılaştırır.

Metadata zip dosyaları Zenodo'nun yayınladığı MD5 değeriyle kontrol edilir.
Zip içindeki dosya yollarına asla güvenilmez: yalnızca dosya adı kullanılır
ve `safe_extract` hedef klasörün dışına çıkacak girdileri reddeder. Her
çalışmanın kaydı `data/raw/download_log.json` dosyasına yazılır. Yeniden
çalıştırınca kaldığı yerden devam eder.

### Düzenleme ve temizleme (`data/organize.py`)

Sınıflarımızın her kaydı için, bu sırayla:

| Kontrol | Manifest'teki durum |
|---|---|
| dosya `meta.txt`'de var ama diskte yok | `missing` |
| SHA-256 özeti daha önceki bir kayıtla aynı | `duplicate_of:<dosya>` |
| veri setini hazırlayanların `error.txt` listesinde (kayıt hatası) | `annotated_error` |
| açılamıyor, 1 sn'den kısa, sessiz, NaN/Inf içeriyor | `invalid: <neden>` |
| hiçbiri değilse | `ok`, dönüştürülür |

Kullanılabilir kayıtlar **tek kanallı, 22 050 Hz, 16 bit PCM WAV**'a
dönüştürülür. Ses seviyesi bilerek **eşitlenmez**: mutlak seviye ortamın bir
parçasıdır (metro ve ofis karşılaştırması). Her satır hem özgün hem
dönüştürülmüş dosyanın SHA-256 özetini saklar; böylece veri setinin her
kopyası doğrulanabilir.

`group_id` kayıt yeridir; `fold` ise kaydın test kaydı olarak yer aldığı
resmî DCASE katmanıdır (1-4). Aynı yerdeki kayıtlar tek bir uzun kayıttan
kesilmiştir; bu yüzden **bölme sırasında bir kayıt yeri tek tarafta
kalmalıdır**. Doğrulayıcı, hiçbir kayıt yerinin iki katmana yayılmadığını
kontrol eder.

Resmî katman listelerinde iki hata var, ikisi de `home` sınıfında: b031 kayıt
yeri (24 kayıt) hem 3. **hem** 4. katmanda listelenmiş, a036 kayıt yeri (18
kayıt) ise hiçbir katmanda yok. `assign_folds` böyle her kayıt yerinin
bütün kayıtlarına tek bir katman verir (adaylar arasından o sınıfın en az
kaydı olan katmanı) ve bunu manifest'teki `fold_source` sütununa yazar.
Düzeltmeden sonra her sınıfın her katmanda 65-81 kaydı var ve hiçbir kayıt
yeri katmanlar arasında bölünmüyor.

Gerçek indirmede sonuç: **1560 kaydın 1521'i kullanılabilir**. Dışarıda
kalan 39 kaydın hepsi, veri setini hazırlayanların kayıt hatası işaretlediği
kayıtlardır (24 orman, 15 metro); hiç kopya, açılamayan, sessiz ya da eksik
kayıt çıkmadı. Bkz. [dataset_report.md](dataset_report.md).

## 2. Ses işleme

| Adım | Fonksiyon | Not |
|---|---|---|
| Yükleme | `audio.preprocess.load_audio` | tek kanallı float32, 22 050 Hz'e yeniden örneklenir (`sr=None` özgün hızı korur) |
| Reddetme | `audio.preprocess.check_audio` | boş, 1 sn'den kısa, sessiz (tepe < 1e-4), NaN/Inf |
| Pencereleme | `audio.preprocess.split_into_clips` | 10 sn'lik pencereler; sondaki parça 5 sn ya da daha uzunsa tutulur |
| FFT | `audio.spectral.fft_spectrum` | Hann penceresi, genlik dBFS cinsinden |
| STFT | `audio.spectral.stft` | NumPy ile yazıldı (çerçeveleme, pencere, FFT); testlerde `librosa.stft(center=False)` ile aynı sonucu verir |
| Spektrogram | `audio.spectral.stft_spectrogram` | en büyük değere göre dB, Hz ve saniye eksenleriyle |
| Güç spektral yoğunluğu (PSD) | `audio.spectral.welch_psd` | Welch ortalaması, tek bir FFT'den daha kararlı |
| Mel | `audio.features.log_mel_spectrogram` | 128 Mel bandı, dB |
| MFCC | `audio.features.mfcc` | 40 katsayı |
| Model girdisi | `audio.features.extract_features` | 264 boyutlu vektör, aşağıya bakın |

### Özellik vektörü (`FEATURE_VERSION = "v1"`, 264 değer)

Çerçeve düzeyinde 132 tanımlayıcı; her biri zaman boyunca **ortalaması** ve
**standart sapması** ile özetlenir (n_fft 2048, hop 512):

- 40 MFCC, 40 Δ-MFCC, 40 ΔΔ-MFCC
- spektral ağırlık merkezi (centroid), bant genişliği, roll-off, sıfır geçiş oranı, RMS
- 7 spektral kontrast bandı

`feature_names()` her sütunun adını verir. `extract_features` içindeki her
değişiklikte `FEATURE_VERSION` artırılmalıdır; eski modeller ve özellik
tabloları o zaman sessizce uyumsuz çalışmak yerine reddedilir.

## 3. Adli inceleme

Bütün kontroller **kanıt değil, ipucudur**; mesajlar "olabilir" der.

| Kontrol | Fonksiyon | Bulgu |
|---|---|---|
| Herhangi bir işlemden önce özgün baytların SHA-256 özeti | `forensics.integrity.sha256_file` | analiz edilen dosyanın kimliği |
| Bayt bayt aynı dosyalar | `forensics.integrity.find_duplicates` | veri seti temizliği |
| Dosya imzasından (magic bytes) gerçek biçim ve uzantı karşılaştırması | `forensics.metadata.detect_container` | `extension_mismatch` |
| WAV başlığındaki boyut ve gerçek boyut | `forensics.metadata.read_riff_chunks` | `riff_size_mismatch` (kesilmiş / sonuna ekleme yapılmış) |
| Gömülü etiketler (ID3, Vorbis, RIFF INFO) | `read_metadata` | `editing_software` (Audacity, FFmpeg/Lavf, Adobe...) |
| Yayın WAV (Broadcast WAV) `bext` kaynak bilgisi | `read_riff_chunks` | `bext_origin` (cihaz, tarih, saat) |
| Standart dışı örnekleme hızı | `forensic_findings` | `unusual_sample_rate` |
| Kayıplı sıkıştırma biçimi | `forensic_findings` | `lossy_format` |
| Yüksek frekanslarda keskin düşüş | `audio.spectral.spectral_cutoff` | `spectral_cutoff`: daha önce kayıplı kodlama ya da yukarı örnekleme |

Sinyal kalitesi (`audio.quality`) dosyanın **kendi** örnekleme hızında
ölçülür: tepe / RMS seviyesi, tepe faktörü (crest factor), DC kayması,
kırpılma oranı ve 50 ms'lik sessiz çerçevelerin payı. Uyarı kodları:
`clipping`, `mostly_silent`, `very_quiet`, `dc_offset`.

Eşikler indirilen 253 özgün kayıt üzerinde ayarlandı. Ortanca RMS seviyesi:
şehir merkezi -37 dBFS, metro istasyonu -44, ev -50, orman -61, ofis -62; en
sessiz kayıt -71,5 dBFS ve hiçbir 50 ms'lik çerçeve -80 dBFS'nin altına
inmiyor. Bu yüzden "sessiz" -80 dBFS'nin altı, "çok sessiz" ise -75
dBFS'nin altındaki genel seviye demektir. İlk sürüm -60 / -50 dBFS
kullanıyordu ve gerçek kayıtların yarısından fazlasını işaretliyordu; eşik
ayarının önemi buradan gelir.

Seviyenin kendisi ortam için güçlü bir ipucudur; ses seviyesinin
eşitlenmemesinin nedeni budur. Otomatik kazanç kontrolü olan telefonlar
sessiz ortamları yükseltir, bu yüzden kullanıcı kayıtları eğitim verisinden
daha yüksek sesli olabilir: 2. kişinin değerlendirmesi gereken, bilinen bir
alan kayması (domain shift) kaynağı.

İndirilen 273 özgün kayıtta motor **hiç** adli bulgu, hiç spektral düşüş ve
ayarlanmış eşiklerle hiç kalite uyarısı üretmedi; temiz, kayıpsız, 24 bitlik
kayıtlardan beklenen de budur.

## 4. Analiz motoru

`soundscape.engine.analyze_file(path)` her şeyi sabit bir sırayla çalıştırır
ve bir `AnalysisResult` döndürür:

| Alan | İçerik |
|---|---|
| `sha256` | dosyanın alındığı hâliyle özeti |
| `metadata` | `read_metadata` çıktısı, WAV için `riff` dahil |
| `signal`, `quality_flags` | kendi örnekleme hızında seviye ve kusurlar |
| `spectral` | baskın frekanslar, bant enerjisi payları, kesilme frekansı |
| `forensic_findings` | `{code, severity, message}` listesi |
| `prediction` | `models.predict` sözleşmesi ya da `None` |
| `y`, `sr` | grafikler için tek kanallı 22 050 Hz sinyal (JSON'da yok) |

`result.to_json()` PDF için rapor verisini verir. Komut satırından:

```powershell
python -m soundscape.engine kayit.wav --out rapor.json
```

Yüklenen dosyalarda `original_name=` ve `include_filesystem=False` verilir
(geçici kopyanın zaman bilgileri anlamsızdır).

## 5. Testler

`pytest` veri seti olmadan çalışır: sesler yapay olarak üretilir, indirme
sahte bir HTTP fonksiyonunun sunduğu bellekteki bir zip ile test edilir ve
veri hattı, her dışarıda bırakma nedenini içeren minyatür sahte bir TUT
klasöründe çalıştırılır.

## 6. Uygulama ve PDF rapor

Sorumlu: 3. kişi. `app/streamlit_app.py` yalnızca sayfayı düzenler; asıl iş
`src/` içindedir ve orada test edilir:

| Parça | Modül | Not |
|---|---|---|
| Yüklenen dosyanın ya da kaydın analizi | `engine.analyze_bytes` | özgün uzantılı geçici dosya, iş bitince silinir; dosya sistemi zaman bilgileri yok |
| Yazılar | `report.presentation` | bütün Türkçe etiketler, uyarılar ve sayı biçimleri; ekran ve PDF ortak kullanır |
| Grafikler | `report.plots` | aynı küçültülmüş veri Plotly (uygulama) ve Matplotlib (PDF) ile çizilir |
| PDF | `report.pdf_report` | fpdf2; Türkçe harfler basılsın diye matplotlib'in veri klasöründeki DejaVu Sans yazı tipi |
| Model durumu | `models.predict.model_info`, `model_metrics` | demo mu eğitilmiş mi, model dosyasındaki kısa ek bilgiler ve başarı ölçüleri |
| Görünüm | `ui.style`, `ui.components` | stil dosyası ve HTML parçaları: başlık, sonuç kartı, bulgular, SHA-256 kartı |

Her ortamın kendi rengi vardır (`presentation.SCENE_THEME`); bu renk sonuç
kartında, olasılık grafiğindeki öndeki çubukta ve PDF'te kullanılır. Diğer
bütün grafik işaretleri tek bir mavi kullanır ve yazılar hiçbir zaman ortam
rengiyle yazılmaz. Uygulamanın HTML'i kaçışlanmış (escape) yazılardan
oluşturulur, çünkü dosya adları ve etiketler dosyanın kendisinden gelir.
Streamlit'in kendi öğelerine (sekmeler, seçim düğmeleri, dosya yükleme alanı)
dokunan birkaç kural onları `data-testid` ile seçer; bir Streamlit sürümü
bunlardan birinin adını değiştirirse yalnızca o görsel dokunuş kaybolur.
Dosya yükleme alanının İngilizce yazısı CSS ile Türkçesiyle değiştirilir,
çünkü Streamlit bunun için bir ayar sunmuyor.

PDF uygulamanın görünümünü tekrarlar: kapak bandı, güven halkalı sonuç kartı,
uyarılar ve bulgular için renkli kutular, çizgili tablolar ve tek sayfada üç
sinyal grafiği.

Uzun kayıtlar çizilmeden önce küçültülür: dalga formu en fazla 2000 aralığın
en küçük ve en büyük değerini tutar (tepeler kaybolmasın diye), spektrogram ve
MFCC sütunlarının ortalaması alınarak en fazla 1200 sütuna indirilir. Yoksa 10
dakikalık bir dosyada 13 milyon örnek ve 26 000 çerçeve olurdu.
Spektrogramın renk ölçeği %5'lik dilimden (5. yüzdelik) başlar; MFCC ölçeği
ise diğerlerinden kat kat büyük olan 1. katsayıyı hesaba katmaz. Böyle
yapılmasa iki harita da neredeyse tek renk görünürdü.

Uygulama analizi dosya içeriğine ve model sürümüne (model dosyasının
değiştirilme zamanı) göre önbelleğe alır; böylece yeni kaydedilen bir model
hemen kullanılır. Mikrofon kayıtları, eğitim kayıtlarının hızı olan 44 100
Hz ile istenir.

`tests/test_app.py` gerçek betiği Streamlit'in `AppTest` aracıyla ekransız
çalıştırır: örnek sinyali seçer, analiz eder ve özeti, SHA-256 özetini, beş
sekmeyi ve iki indirmeyi kontrol eder. Son kullanıcılar için kılavuz:
[kullanim_kilavuzu.md](kullanim_kilavuzu.md).

## 7. Model eğitimi ve değerlendirme

Sorumlu: 2. kişi. `python -m soundscape.models.train` şu adımları izler:

1. **Bölme:** `features.npz` (1521 kayıt, 264 özellik) kayıt yerine göre
   (`groups`) iki kez `GroupShuffleSplit` ile eğitim / doğrulama / test
   olarak ayrılır (1090 / 210 / 221). `check_split` her sınıfın her bölümde
   olduğunu ve hiçbir kayıt yerinin iki bölümde birden bulunmadığını kontrol
   eder.
2. **Ayarlama:** SVM (RBF çekirdek, ölçekleyici pipeline içinde) ve Random
   Forest, eğitim verisinde `GridSearchCV(cv=GroupKFold(5), scoring="f1_macro")`
   ile ayarlanır. İki modelde de `class_weight="balanced"`: orman kayıtları
   diğerlerinden çok.
3. **Seçim:** adaylar doğrulama verisinde makro F1 ile karşılaştırılır. SVM
   0,79, Random Forest 0,72; SVM seçildi.
4. **Eşikler:** düşük güven eşikleri, kazanan ayarlarla eğitim + doğrulama
   verisinin `GroupKFold(5)` çapraz doğrulama tahminlerinden seçilir
   (`evaluate.suggest_thresholds`). Yalnızca doğrulama verisi bunun için az:
   hatalar birkaç kayıt yerinde toplanıyor ve 210 kayıtta seçilen eşikler
   tutarsız çıktı. Kural: uyarı çıkmayan tahminlerin en az %95'i doğru olsun,
   ama olabildiğince az tahmin belirsiz sayılsın. Sonuç: %80 ve 10 puan.
5. **Test:** kazanan, eğitim + doğrulama verisiyle yeniden eğitilir ve test
   verisinde yalnızca bir kez değerlendirilir: doğruluk %93,2, makro F1 0,89.
   Model dosyasına adı, test doğruluğu, scikit-learn sürümü ve bütün ölçüler
   (`metrics`) yazılır; uygulama bunları kenar çubuğunda gösterir.
6. **Çıktılar:** `docs/sonuclar/` klasörüne `sonuclar.json`, `ozet.md`,
   `karisiklik_matrisi.png` ve `yanlis_tahminler.csv` yazılır.

**Tanınmayan sesler.** RBF çekirdekli SVM, eğitim kayıtlarından uzak her
noktada aynı olasılıkları verir. Kaydedilen modelde bu cevap "ev, %95" idi:
düdük, beyaz gürültü ve internetten alınan bir orman kaydı (RMS -26 dBFS;
eğitimdeki orman kayıtlarının ortancası -59 dBFS) hep bu sonucu alıyordu.
`models/familiarity.py` bu yüzden kaydın ölçeklenmiş özellik uzayında en yakın
eğitim kaydına uzaklığını ölçer; uzun kayıtlarda pencerelerin ortancası alınır.
Sınır (21,1), `GroupKFold(5)` ile görülmemiş yerlerdeki kayıtların %95'i altında
kalacak biçimde seçildi. Testte 221 kaydın hiçbiri sınırı aşmadı. Sınır
aşılınca `unfamiliar` ve `uncertain` `True` olur; ekran ve PDF ortam adı yerine
"Tanınmayan ses" yazar.

Kayıtların seviyesi, frekans dengesi ve sıkıştırması değiştirilmiş kopyalarıyla
eğitmek de denendi. Çapraz doğrulamada bozulmuş kayıtlarda doğruluk %47'den
%79'a çıktı, ama temiz kayıtlarda %86'dan %81'e düştü ve internetten alınan iki
örnek kayıt yine yanlış tahmin edildi; bu yüzden model değiştirilmedi.

Kontrol bir güvence değildir: eğitim kayıtlarına benzeyen ama başka bir yerde
alınmış bir ses (örneğin otobüs içi) sınırın altında kalabilir.

**SVM olasılıkları.** SVM'de `SVC(probability=True)` kullanılıyor. scikit-learn
1.9 bunun yerine `CalibratedClassifierCV` öneriyor ve seçeneğin 1.11'de
kalkacağını söylüyor. Önerilen yöntem denendi: doğruluk aynı kaldı, ama hemen
her tahmine %70–90 arasında güven verdi ve güven, doğru ile yanlış tahmini
ayırt etmez oldu (çapraz doğrulamada uyarı çıkmayan ve çıkan tahminlerin
doğruluğu neredeyse aynı). `probability=True` ile doğru tahminlerde ortalama
güven %91, yanlışlarda %66. Bu yüzden eski yöntem korundu ve
`requirements.txt` scikit-learn'ü 1.9 sürümüne sabitler; bu, kaydedilen model
dosyasının her yerde aynı sürümle açılması için de gerekli.

**Hata analizi.** Testteki 15 hatanın çoğu ev ile ofis arasında: iki sakin
iç mekân, ikisinde de alçak uğultu ve ara sıra konuşma var. Metro
istasyonunun iki kaydı ev sanıldı. Hatalar birkaç yerde toplanıyor: ofis
sanılan 8 ev kaydının hepsi aynı kayıt yerinden (`b029`) geliyor, o yerin 24
test kaydının üçte biri. Yani model tek tek kayıtlardan çok, bazı yerlerin
genel sesini karıştırıyor. Dinlemek için tam liste:
`docs/sonuclar/yanlis_tahminler.csv`.

**Süre.** 10 saniyelik bir dosyanın analizi yaklaşık 0,2 saniye sürer;
bunun neredeyse tamamı dosyayı okuma ve özellik çıkarmadır, modelin tahmini
milisaniyenin altında.

**CNN deneyi.** `python -m soundscape.models.cnn` (PyTorch gerekir,
`requirements-cnn.txt`) aynı bölmeyle, 64 bantlı log-Mel spektrogramlar
üzerinde dört evrişim bloklu küçük bir ağ eğitir. Eğitimde zamanda kaydırma
ve SpecAugment benzeri frekans / zaman maskeleri kullanılır; doğrulama makro
F1'i en iyi olan tur saklanır (yaklaşık 98 000 parametre, işlemcide 6
dakika). Testte doğruluk %91,0, makro F1 0,83: SVM'in (%93,2 ve 0,89)
gerisinde. Ofiste SVM'den biraz iyi (F1 0,83 ve 0,78), metro istasyonunda
belirgin kötü (0,59 ve 0,87). Yaklaşık 1 000 eğitim kaydı ve her ortam için
birkaç düzine kayıt yeri, bir ağın özellikleri kendisi öğrenmesi için az.
Uygulama bu yüzden ve PyTorch'a (yaklaşık 200 MB) ihtiyaç duymasın diye
SVM'i kullanır. Ayrıntılar: `docs/sonuclar/ozet.md`.
