# SoundScape AI

Ses adli bilişim özellikleriyle yapay zekâ tabanlı akustik ortam sınıflandırma.
SoundScape AI, bir ses kaydının **hangi tür ortamda** alındığını tahmin eder:

| Ortam | Koddaki etiket |
|---|---|
| Şehir merkezi / cadde | `city_center` |
| Orman / doğa | `forest_path` |
| Ofis | `office` |
| Ev | `home` |
| Metro istasyonu | `metro_station` |

> SoundScape AI bir ortam *türü* tahmin eder. Coğrafi konum ya da adres
> tespiti yapmaz.

**Durum:** veri hattı, ses işleme, adli inceleme, analiz motoru, uygulama
(grafikler, mikrofon kaydı, PDF rapor) ve model eğitimi tamamlandı ve test
edildi (bkz. [docs/technical.md](docs/technical.md)). Uygulama eğitilmiş
**SVM** modelini kullanır: modelin hiç görmediği 221 test kaydında doğruluk
**%93,2**, makro F1 **0,89** (bkz. [Sonuçlar](#sonuçlar)).

## Hızlı başlangıç

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                 # bütün testler yapay ses kullanır
streamlit run app/streamlit_app.py
```

Eğitilmiş model (`models/best_model.joblib`, yaklaşık 2 MB) depoda olduğu
için uygulama ilk açılışta gerçek tahmin yapar. Otomatik testlerde (CI)
Python 3.12 kullanılır. İsteğe bağlı CNN deneyi için
`pip install -r requirements-cnn.txt` gerekir.

## Uygulama

`streamlit run` komutundan sonra http://localhost:8501 adresini açın. Ses bir
dosya yüklemesinden (WAV, MP3, FLAC, OGG), mikrofon kaydından ya da
uygulamadaki yapay örnek sesten gelir. Uygulama şunları gösterir:

- tahmin edilen ortam, güven oranı ve belirsizlik uyarısı;
- her sınıfın olasılığı ve uzun kayıtlarda her 10 saniyelik pencerenin olasılıkları;
- dalga formu, log-Mel spektrogram ve MFCC grafikleri;
- SHA-256 özeti, teknik metadata ve gömülü etiketler;
- adli bulgular, kayıt kalitesi, seviye ve frekans özeti;
- PDF rapor ve ham sonuçların JSON dosyası.

Her ekranı, hata mesajlarını, eğitilmiş modelin bağlanmasını ve uygulamanın
Streamlit Community Cloud'da yayınlanmasını kullanım kılavuzu anlatır:
[docs/kullanim_kilavuzu.md](docs/kullanim_kilavuzu.md).

## Veri hattı

```
Zenodo ──download──► data/raw/ ──organize──► data/processed/ + data/manifest.csv
       ──validate──► docs/dataset_report.md
       ──features_table──► data/features/features.npz
       ──train──► models/best_model.joblib ──► app/streamlit_app.py
```

```powershell
pip install -e .                            # bir kez; `soundscape` paketini içe aktarılabilir yapar
python -m soundscape.data.download          # 1. kişi: ~3,6 GB, kaldığı yerden devam eder
python -m soundscape.data.organize          # 1. kişi
python -m soundscape.data.validate          # 1. kişi
python -m soundscape.data.features_table    # 1. kişi
python -m soundscape.models.train           # 2. kişi: modeli eğitir, docs/sonuclar/ yazar
python -m soundscape.models.cnn             # isteğe bağlı CNN deneyi (requirements-cnn.txt)
python -m soundscape.engine kayit.wav       # tek bir dosyanın tam analizi, JSON olarak
```

## Veri seti

**TUT Acoustic Scenes 2017, geliştirme veri seti** (DCASE 2017 Görev 1,
[Zenodo 400515](https://doi.org/10.5281/zenodo.400515)): 15 ortam, her
ortamda 312 adet 10 saniyelik kayıt, 24 bit stereo 44,1 kHz. Bizim beş
sınıfımızın hepsi veri setinde var. Lisans: yalnızca ticari olmayan kullanım.

- İndirici yalnızca bizim beş sınıfımızı indirir (10,7 GB yerine 1560 kayıt,
  ~3,6 GB). Bunu uzaktaki zip dosyalarını HTTP bayt aralığı (Range)
  istekleriyle okuyarak yapar ve her kaydın CRC-32 değerini doğrular.
- Kopyalar, veri setini hazırlayanların kayıt hatası işaretlediği kayıtlar ve
  açılamayan / sessiz kayıtlar dışarıda bırakılır. Temiz kayıtlar tek kanallı,
  22,05 kHz, 16 bit WAV'a dönüştürülür. Ayrıntılar ve sayılar:
  [docs/dataset_report.md](docs/dataset_report.md).
- **Veri kayıt yerine göre bölünür, asla rastgele bölünmez.** Kayıtlar daha
  uzun kayıtlardan kesilmiştir; rastgele bölmede aynı kaydın parçaları hem
  eğitim hem test kümesine düşer ve doğruluk yanıltıcı biçimde yüksek çıkar.
  Manifest'teki `group_id` ya da resmî `fold` sütunu kullanılmalıdır.
- Verinin kendisi asla bu depoya eklenmez.

Kayıtlar Finlandiya'da alınmıştır. Kendi telefon kayıtlarımızda doğruluğun
daha düşük çıkması beklenir; bu farkı ölçmek değerlendirmenin bir parçasıdır.

## Sonuçlar

Veri kayıt yerine göre bölündü: 79 kayıt yerinden 1521 kayıt; eğitim 1090,
doğrulama 210, test 221. İki model ızgara aramasıyla ayarlandı ve doğrulama
verisinde karşılaştırıldı:

| Model | Doğrulama makro F1 | Doğrulama doğruluğu |
|---|---|---|
| **SVM (seçildi)** | **0,79** | **%83,3** |
| Random Forest | 0,72 | %80,5 |
| CNN, log-Mel spektrogram (deney) | 0,77 | %89,0 |

Seçilen SVM, eğitim + doğrulama verisiyle yeniden eğitildi ve test verisinde
bir kez denendi: **doğruluk %93,2, makro F1 0,89**. Şehir merkezi ve orman
neredeyse hatasız (F1 0,99); en çok karışan ikili **ev ve ofis** (iki sakin iç
mekân). Dosya başına analiz yaklaşık 0,2 saniye sürer.

Spektrogramdan doğrudan öğrenen küçük bir CNN de aynı bölmeyle denendi:
testte doğruluk %91,0, makro F1 0,83. Ofiste SVM'den biraz iyi, metro
istasyonunda belirgin biçimde kötü. Bu veri boyutunda elle tasarlanmış
özellikler daha iyi sonuç verdi; uygulama SVM'i kullanmaya devam ediyor.

Düşük güven uyarısının eşikleri (en yüksek olasılık %80, ilk iki ortamın farkı
10 puan) 1300 kaydın çapraz doğrulama tahminlerinden seçildi. Testte
tahminlerin %88'inde uyarı çıkmadı ve bunların %99'u doğruydu; "belirsiz"
denenlerin ise yalnızca yarısı doğruydu.

Model yalnızca bu beş ortamı bilir. Eğitim kayıtlarının hiçbirine benzemeyen
bir seste (düdük, stüdyoda düzenlenmiş efekt, çok yüksek sesli kayıt) olasılık
yine yüksek çıkabildiği için ayrı bir kontrol var: böyle bir kayıtta uygulama
ortam adı yerine **tanınmayan ses** yazar. Testteki 221 gerçek kaydın hiçbiri
yanlışlıkla tanınmayan sayılmadı.

Karşılaştırma tabloları, karışıklık matrisi, en emin olunan yanlış tahminler
ve CNN deneyi: [docs/sonuclar/ozet.md](docs/sonuclar/ozet.md).

![Karışıklık matrisi](docs/sonuclar/karisiklik_matrisi.png)

## Proje yapısı

```
soundscape-ai/
├── app/streamlit_app.py        # kullanıcı arayüzü (yalnızca sayfa düzeni)
├── app/assets/logo.svg         # logo
├── .streamlit/config.toml      # tema ve yükleme sınırı
├── src/soundscape/
│   ├── config.py               # ortak sabitler: örnekleme hızı, sınıflar, eşikler
│   ├── engine.py               # tek çağrı = bir dosyanın tam analizi
│   ├── audio/                  # ön işleme, özellikler, spektral analiz (FFT/STFT), kalite
│   ├── forensics/              # bütünlük (SHA-256), metadata + adli bulgular
│   ├── data/                   # indirme, düzenleme, doğrulama, özellik tablosu
│   ├── models/                 # eğitim, değerlendirme, tahmin, sonuç özeti, CNN deneyi
│   ├── report/                 # Türkçe metinler, grafikler, PDF rapor
│   └── ui/                     # uygulamanın görünümü: stil dosyası ve HTML parçaları
├── docs/                       # teknik belge, kullanım kılavuzu, veri seti raporu
├── docs/sonuclar/              # eğitimin ürettiği tablolar, grafikler, hata listesi
├── tests/                      # pytest, yalnızca yapay ses
├── data/                       # raw/ processed/ features/ (git'e eklenmez)
├── models/best_model.joblib    # uygulamanın kullandığı model (diğer modeller git'e eklenmez)
├── notebooks/                  # deneme ve keşif çalışmaları
└── .github/workflows/tests.yml # CI: her push ve PR'da pytest
```

## Modüller arası sözleşmeler

Bu fonksiyon imzaları sayesinde üç bölüm aynı anda geliştirilebilir. Yalnızca
ekipçe karar verilerek değiştirilir.

| Fonksiyon | Modül | Döndürdüğü |
|---|---|---|
| `load_audio(path)` | `audio.preprocess` | `(y, sr)`: 22 050 Hz tek kanallı float32 sinyal, ya da `AudioError` |
| `split_into_clips(y, sr)` | `audio.preprocess` | 10 saniyelik pencerelerin listesi |
| `extract_features(y, sr)` | `audio.features` | `FEATURE_DIM` boyutlu vektör; eğitimin ve uygulamanın tek girdisi |
| `sha256_file(path)` / `sha256_bytes(data)` | `forensics.integrity` | onaltılık (hex) özet |
| `read_metadata(path)` | `forensics.metadata` | teknik özellikler, etiketler, WAV bölümleri (sözlük) |
| `forensic_findings(meta, cutoff_hz)` | `forensics.metadata` | `{code, severity, message}` listesi |
| `stft_spectrogram(y, sr)` / `fft_spectrum(y, sr)` | `audio.spectral` | grafikler için eksenler + dB matrisi / spektrum |
| `analyze_file(path)` | `engine` | `AnalysisResult`: yukarıdakilerin hepsi + tahmin, `to_json()` |
| `analyze_bytes(data, file_name)` | `engine` | aynısı, bellekteki bir yükleme ya da kayıt için |
| `build_pdf_report(result)` | `report.pdf_report` | bir `AnalysisResult` için PDF baytları |
| `save_feature_table` / `load_feature_table` | `data.features_table` | X, y, groups, folds, paths içeren `features.npz` |
| `save_model_bundle(pipeline, **extra)` | `models.predict` | `models/best_model.joblib`; kısa ek bilgiler (ör. `model_name`, `accuracy`) uygulamada görünür |
| `model_info()` | `models.predict` | demo mu eğitilmiş mi, artı bu ek bilgiler |
| `model_metrics()` | `models.predict` | eğitimde kaydedilen başarı ölçüleri (karşılaştırma, test raporu, eşikler) |
| `predict(path)` / `predict_signal(y, sr)` | `models.predict` | `label`, `confidence`, `probabilities`, `uncertain`, `unfamiliar`, `is_demo`, ... |

`extract_features` değiştirilirse `FEATURE_VERSION` da artırılmalıdır; eski
özelliklerle eğitilmiş modeller o zaman yüklenmeyi reddeder.

## Ekip

| Rol | Üye | Sorumlu olduğu yer |
|---|---|---|
| Ses İşleme ve Sistem Mimarisi | 1. kişi | `audio/`, `forensics/`, `data/`, testler, CI |
| Makine Öğrenmesi Mühendisliği | 2. kişi | `models/` |
| Uygulama Geliştirme ve Entegrasyon | 3. kişi | `app/`, `report/`, `ui/` |

Açık işler kodda `YAPILACAK (N. kişi)` olarak işaretlenir; şu anda açık iş yok.

## Çalışma düzeni

1. `main` dalına asla doğrudan push yapılmaz. Bir dal açılır: `feature/<konu>`.
2. Pull request açılır; başka bir üye inceler ve birleştirir.
3. Birleştirmeden önce CI yeşil olmalıdır.

## Yol haritası

**1. aşama: temel**
- [x] Ortam, klasör yapısı, ortak sözleşmeler
- [x] Veri setini indirme, temizleme ve düzenleme
- [x] Ön işleme, FFT/STFT, MFCC ve Log-Mel özellikleri
- [x] Random Forest ve SVM
- [x] Temel arayüz ve tahmin (demo modu)

**2. aşama: profesyonel**
- [x] Uygulamada dalga formu, spektrogram ve MFCC grafikleri
- [x] Metadata analizi, adli bulgular ve SHA-256 bütünlük kontrolü
- [x] Modüler analiz motoru
- [x] Model karşılaştırma ve hata analizi
- [x] Düşük güven uyarısı (eşikler çapraz doğrulamayla ayarlandı)
- [x] Tanınmayan ses kontrolü
- [x] Otomatik testler
- [x] Ayrıntılı README

**3. aşama: zaman kalırsa**
- [x] Log-Mel spektrogramlar üzerinde CNN (deney; bkz. Sonuçlar)
- [x] Mikrofon kaydı
- [x] PDF analiz raporu
- [ ] Docker (ekip şimdilik kullanmamaya karar verdi; hazır hâli `feature/docker` dalında)
- [ ] Çevrimiçi demo (Streamlit Community Cloud): uygulama ve model hazır, bkz. kullanım kılavuzu

## Sınırlamalar

- Yalnızca beş sınıf var; başka her ses bunlardan birine zorla yerleştirilir,
  bu yüzden düşük güven uyarısına bakın.
- Model Finlandiya'da, aynı tür cihazla alınmış kayıtlarla eğitildi. Test
  sonuçları da bu veri setinden; başka ülkelerde ve telefonla alınan
  kayıtlarda doğruluk düşebilir. En sık karışan ortamlar ev ve ofis.
- Yüklenen dosyalar çözülmek için geçici bir dosyaya yazılır ve hemen silinir.
- Mikrofon kayıtları eğitim kayıtlarından farklıdır (telefon ve dizüstü
  mikrofonları, otomatik kazanç kontrolü); bu, doğruluğu düşürebilir.
