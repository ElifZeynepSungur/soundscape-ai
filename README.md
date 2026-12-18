<div align="center">

<img src="app/assets/logo.svg" width="96" height="96" alt="SoundScape AI logosu">

# SoundScape AI

**Bir ses kaydını dinler, hangi ortamda alındığını söyler ve dosyayı adli açıdan inceler.**

[![Testler](https://github.com/ElifZeynepSungur/soundscape-ai/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ElifZeynepSungur/soundscape-ai/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![librosa](https://img.shields.io/badge/librosa-ses_i%C5%9Fleme-4B8BBE)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![Test doğruluğu %93,2](https://img.shields.io/badge/test_do%C4%9Frulu%C4%9Fu-%2593%2C2-2ea44f)

[Özellikler](#özellikler) •
[Ekran görüntüleri](#ekran-görüntüleri) •
[Nasıl çalışır?](#nasıl-çalışır) •
[Sonuçlar](#sonuçlar) •
[Kurulum](#kurulum)

<br>

<img src="docs/ekran/tur.gif" width="100%" alt="Uygulamada kısa bir tur: ana sayfa, orman kaydının tahmini, spektrogram, dosya bütünlüğü, adli analiz ve rapor sekmesi">

</div>

<br>

SoundScape AI, bir ses kaydının **hangi tür ortamda** alındığını beş ortam
arasından tahmin eder. Aynı anda dosyanın kendisini de inceler: SHA-256
özetini alır, gerçek dosya biçimine, gömülü etiketlere, kırpılma ve
sıkıştırma izlerine bakar. Sonuçlar etkileşimli grafiklerle gösterilir ve tek
tıkla Türkçe PDF rapor olarak indirilir.

| 🏙️ Şehir merkezi / cadde | 🌲 Orman / doğa | 🏢 Ofis | 🏠 Ev | 🚇 Metro istasyonu |
|:---:|:---:|:---:|:---:|:---:|
| trafik, kalabalık, korna | kuş, rüzgâr, yaprak | klavye, havalandırma | ev aletleri, televizyon | tren, anons, yankı |

> [!NOTE]
> SoundScape AI bir ortam **türü** tahmin eder. Coğrafi konum ya da adres
> bulmaz.

## Özellikler

| Özellik | Ayrıntı |
|---|---|
| 🎯 **Ortam&nbsp;tahmini** | Beş ortamın her biri için olasılık. Uzun kayıtlarda her 10 saniyelik pencere ayrı incelenir ve zaman çizelgesinde gösterilir. |
| 📈 **%93,2&nbsp;test&nbsp;doğruluğu** | Modelin hiç görmediği, eğitimde hiç bulunmamış yerlerde alınmış 221 kayıtta ölçüldü. |
| ❓ **Dürüst&nbsp;belirsizlik** | Model emin değilse sonucu "belirsiz" diye işaretler; eğitimdeki seslere hiç benzemeyen bir kayıtta ortam adı yerine **tanınmayan ses** yazar. |
| 🔐 **Bütünlük** | Dosyanın SHA-256 özeti, üzerinde hiçbir işlem yapılmadan önce alınır. |
| 🕵️ **Adli&nbsp;inceleme** | Uzantı ile gerçek biçimin uyuşmaması, kesilmiş WAV başlığı, düzenleme yazılımı izleri, kayıplı sıkıştırma, yüksek frekanslardaki keskin düşüş, kırpılma ve sessizlik. |
| 📊 **Etkileşimli&nbsp;grafikler** | Dalga formu, log-Mel spektrogram, MFCC ve frekans bantları; yakınlaştırılabilir, üzerine gelince değer gösterir. |
| 🎙️ **Üç&nbsp;ses&nbsp;kaynağı** | Dosya yükleme (WAV, MP3, FLAC, OGG), tarayıcıdan mikrofon kaydı ya da yerleşik örnek sinyal. |
| 📄 **Rapor** | Grafikli Türkçe PDF rapor ve ham sonuçların JSON dosyası. |

## Ekran görüntüleri

<table>
  <tr>
    <td colspan="2"><b>Ana sayfa</b><br><img src="docs/ekran/ana_sayfa.png" width="100%" alt="Ana sayfa: ses yükleme alanı ve tanınan beş ortam"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Tahmin</b>: ortam, güven oranı ve her ortamın olasılığı<br><img src="docs/ekran/tahmin.png" width="100%" alt="Metro istasyonu kaydı yüzde 95 güvenle tahmin edilmiş, altında beş ortamın olasılık grafiği"></td>
  </tr>
  <tr>
    <td width="50%"><b>Adli uyarı</b>: uzantısı .wav ama içi MP3 olan dosya<br><img src="docs/ekran/adli_ozet.png" width="100%" alt="Sonuç kartında 1 adli uyarı rozeti"></td>
    <td width="50%"><b>Belirsiz tahmin</b>: model emin olmadığını açıkça söyler<br><img src="docs/ekran/belirsiz.png" width="100%" alt="Sonuç kartında belirsiz tahmin rozeti ve uyarı mesajı"></td>
  </tr>
  <tr>
    <td width="50%"><b>Bütünlük ve metadata</b><br><img src="docs/ekran/butunluk.png" width="100%" alt="SHA-256 parmak izi ve dosyanın teknik bilgileri"></td>
    <td width="50%"><b>Adli analiz</b><br><img src="docs/ekran/adli_analiz.png" width="100%" alt="Adli bulgular, ses seviyesi tablosu ve frekans bantları grafiği"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Log-Mel spektrogram</b>: bir orman kaydı<br><img src="docs/ekran/spektrogram.png" width="100%" alt="Orman kaydının log-Mel spektrogramı"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Rapor</b>: PDF ve JSON olarak indirme<br><img src="docs/ekran/rapor_sekmesi.png" width="100%" alt="PDF analiz raporu ve JSON indirme kartları"></td>
  </tr>
</table>

## Nasıl çalışır?

```mermaid
flowchart LR
    IN(["🎧 Ses"])
    IN --> ADLI["🔐 SHA-256<br/>🕵️ Adli bulgular"]
    IN --> OZ["🎼 264 özellik<br/>MFCC, Δ, ΔΔ"]
    OZ --> SVM["🤖 SVM"]
    SVM --> DEC{"Emin mi?"}
    DEC -- evet --> ENV["🎯 Ortam"]
    DEC -- hayır --> UNC["❓ Belirsiz /<br/>tanınmayan"]
    ADLI & ENV & UNC --> OUT(["📊 Ekran<br/>📄 PDF, JSON"])

    classDef girdi fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef adli fill:#6d28d9,stroke:#4c1d95,color:#ffffff
    classDef model fill:#0e7490,stroke:#164e63,color:#ffffff
    classDef sonuc fill:#15803d,stroke:#14532d,color:#ffffff
    classDef uyari fill:#b45309,stroke:#78350f,color:#ffffff
    class IN girdi
    class ADLI adli
    class OZ,SVM,DEC model
    class ENV,OUT sonuc
    class UNC uyari
```

- **Ön işleme:** Ses tek kanala ve 22 050 Hz'e çevrilir, 10 saniyelik
  pencerelere bölünür. SHA-256 özeti ve adli kontroller bundan önce, dosyanın
  özgün baytları üzerinde yapılır.
- **Özellikler:** Her 10 saniyelik pencereden 40 MFCC katsayısı, bunların
  birinci ve ikinci türevleri, spektral ağırlık merkezi, bant genişliği,
  roll-off, sıfır geçiş oranı, RMS ve 7 spektral kontrast bandı çıkarılır.
  Her birinin zaman boyunca ortalaması ve standart sapması 264 sayılık
  vektörü oluşturur.
- **Model:** RBF çekirdekli bir SVM her ortam için bir olasılık verir;
  kaydın sonucu pencerelerin ortalamasıdır.
- **Belirsizlik:** En yüksek olasılık %80'in altındaysa ya da ilk iki ortam
  arasındaki fark 10 puandan azsa sonuç "belirsiz" sayılır.
- **Tanınmayan ses:** Kaydın özellikleri en yakın eğitim kaydından çok
  uzaksa (düdük, stüdyo efekti, çok yüksek sesli bir kayıt) uygulama bir
  ortam uydurmak yerine "tanınmayan ses" der.

Ayrıntılar: [teknik belge](docs/technical.md) ·
[kullanım kılavuzu](docs/kullanim_kilavuzu.md).

## Sonuçlar

| Test doğruluğu | Makro F1 | Test kaydı | Kayıt yeri |
|:---:|:---:|:---:|:---:|
| **%93,2** | **0,89** | **221** | **79** |

Veri **kayıt yerine göre** bölündü: 79 yerden 1521 kayıt; eğitim 1090,
doğrulama 210, test 221. Aynı yerde alınmış kayıtlar hep aynı bölümde kalır,
yani model test sırasında daha önce "duyduğu" bir yeri tanıyarak puan
toplayamaz.

| Ortam | Kesinlik | Duyarlılık | F1 |
|---|:---:|:---:|:---:|
| 🏙️ Şehir merkezi / cadde | %100 | %97 | 0,99 |
| 🌲 Orman / doğa | %100 | %98 | 0,99 |
| 🏢 Ofis | %68 | %90 | 0,78 |
| 🏠 Ev | %86 | %79 | 0,83 |
| 🚇 Metro istasyonu | %91 | %83 | 0,87 |

Şehir merkezi ve orman neredeyse hatasız. En çok karışan ikili **ev ve
ofis**: ikisi de sakin iç mekânlar.

İki klasik model ızgara aramasıyla ayarlandı ve doğrulama verisinde
karşılaştırıldı; spektrogramdan doğrudan öğrenen küçük bir CNN de aynı
bölmeyle denendi:

| Model | Doğrulama makro F1 | Doğrulama doğruluğu | Test doğruluğu |
|---|:---:|:---:|:---:|
| **SVM (seçildi)** | **0,79** | **%83,3** | **%93,2** |
| Random Forest | 0,72 | %80,5 | – |
| CNN, log-Mel spektrogram (deney) | 0,77 | %89,0 | %91,0 |

Bu veri boyutunda elle tasarlanmış özelliklerle çalışan SVM, CNN'den daha
iyi sonuç verdi; uygulama daha hafif olduğu için de SVM kullanıyor.

<table>
  <tr>
    <td width="50%" align="center"><b>SVM karışıklık matrisi</b><br><img src="docs/sonuclar/karisiklik_matrisi.png" width="100%" alt="SVM karışıklık matrisi"></td>
    <td width="50%" align="center"><b>CNN karışıklık matrisi</b><br><img src="docs/sonuclar/cnn_karisiklik_matrisi.png" width="100%" alt="CNN karışıklık matrisi"></td>
  </tr>
</table>

Belirsizlik eşikleri 1300 kaydın çapraz doğrulama tahminlerinden seçildi.
Testte tahminlerin %88'inde uyarı çıkmadı ve bunların **%99'u doğruydu**;
"belirsiz" denenlerin ise yalnızca yarısı doğruydu. Testteki 221 gerçek
kaydın hiçbiri yanlışlıkla "tanınmayan ses" sayılmadı.

Bütün tablolar, en emin olunan yanlış tahminler ve CNN deneyinin
ayrıntıları: [docs/sonuclar/ozet.md](docs/sonuclar/ozet.md).

## Kurulum

Python 3.12 ile:

```powershell
git clone https://github.com/ElifZeynepSungur/soundscape-ai.git
cd soundscape-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Uygulama tarayıcıda http://localhost:8501 adresinde açılır. Eğitilmiş model
(`models/best_model.joblib`, yaklaşık 2 MB) depoda olduğu için ilk açılışta
gerçek tahmin yapar. Denemek için kendi kaydınızı yükleyin, mikrofonla en az
10 saniye kaydedin ya da **Örnek sinyal** düğmesine basın.

```powershell
pytest                                 # bütün testler yapay ses kullanır
```

Testler her push ve pull request'te GitHub Actions'ta da çalışır. İsteğe
bağlı CNN deneyi için `pip install -r requirements-cnn.txt` gerekir.

## Veri seti

**TUT Acoustic Scenes 2017, geliştirme veri seti** (DCASE 2017 Görev 1,
[Zenodo 400515](https://doi.org/10.5281/zenodo.400515)): 15 ortam, her
ortamda 312 adet 10 saniyelik kayıt, 24 bit stereo 44,1 kHz. Beş ortamımızın
hepsi bu veri setinde var. Lisans: yalnızca ticari olmayan kullanım.

- İndirici yalnızca bu beş ortamı indirir (10,7 GB yerine 1560 kayıt,
  ~3,6 GB). Bunu uzaktaki zip dosyalarını HTTP bayt aralığı (Range)
  istekleriyle okuyarak yapar ve her kaydın CRC-32 değerini doğrular.
- Kopyalar, veri setini hazırlayanların hatalı diye işaretlediği kayıtlar ve
  açılamayan ya da sessiz kayıtlar dışarıda bırakılır. Temiz kayıtlar tek
  kanallı, 22,05 kHz, 16 bit WAV'a dönüştürülür. Ayrıntılar ve sayılar:
  [docs/dataset_report.md](docs/dataset_report.md).
- Veri asla rastgele bölünmez: kayıtlar daha uzun kayıtlardan kesildiği için
  rastgele bölmede aynı kaydın parçaları hem eğitim hem test kümesine düşer
  ve doğruluk yanıltıcı biçimde yüksek çıkar.
- Verinin kendisi bu depoda yoktur.

## Sınırlamalar

- Yalnızca beş ortam var. Başka bir ses bunlardan birine benzetilir; bu
  yüzden belirsizlik uyarısına ve "tanınmayan ses" sonucuna dikkat edin.
- Model Finlandiya'da, aynı tür cihazla alınmış kayıtlarla eğitildi. Başka
  ülkelerde ve telefonla alınan kayıtlarda doğruluk düşebilir; telefon ve
  dizüstü mikrofonlarının otomatik kazanç kontrolü de sesi farklılaştırır.
- Adli bulgular kanıt değil, incelenmesi gereken ipuçlarıdır.
- Yüklenen dosyalar çözülmek için geçici bir dosyaya yazılır ve hemen
  silinir.

## Geliştiriciler için

<details>
<summary><b>Veri hattı ve model eğitimi</b></summary>

```
Zenodo ──download──► data/raw/ ──organize──► data/processed/ + data/manifest.csv
       ──validate──► docs/dataset_report.md
       ──features_table──► data/features/features.npz
       ──train──► models/best_model.joblib ──► app/streamlit_app.py
```

```powershell
pip install -e .                            # bir kez; `soundscape` paketini içe aktarılabilir yapar
python -m soundscape.data.download          # ~3,6 GB, kaldığı yerden devam eder
python -m soundscape.data.organize
python -m soundscape.data.validate
python -m soundscape.data.features_table
python -m soundscape.models.train           # modeli eğitir, docs/sonuclar/ klasörünü yazar
python -m soundscape.models.cnn             # isteğe bağlı CNN deneyi (requirements-cnn.txt)
python -m soundscape.engine kayit.wav       # tek bir dosyanın tam analizi, JSON olarak
```

</details>

<details>
<summary><b>Proje yapısı</b></summary>

```
soundscape-ai/
├── app/streamlit_app.py        # kullanıcı arayüzü (yalnızca sayfa düzeni)
├── app/assets/logo.svg         # logo
├── .streamlit/config.toml      # tema ve yükleme sınırı
├── src/soundscape/
│   ├── config.py               # ortak sabitler: örnekleme hızı, sınıflar, eşikler
│   ├── engine.py               # tek çağrı = bir dosyanın tam analizi
│   ├── audio/                  # ön işleme, özellikler, spektral analiz (FFT/STFT), kalite
│   ├── forensics/              # bütünlük (SHA-256), metadata ve adli bulgular
│   ├── data/                   # indirme, düzenleme, doğrulama, özellik tablosu
│   ├── models/                 # eğitim, değerlendirme, tahmin, sonuç özeti, CNN deneyi
│   ├── report/                 # Türkçe metinler, grafikler, PDF rapor
│   └── ui/                     # uygulamanın görünümü: stil dosyası ve HTML parçaları
├── docs/                       # teknik belge, kullanım kılavuzu, veri seti raporu
├── docs/sonuclar/              # eğitimin ürettiği tablolar, grafikler, hata listesi
├── docs/ekran/                 # README'deki ekran görüntüleri
├── tests/                      # pytest, yalnızca yapay ses
├── data/                       # raw/ processed/ features/ (git'e eklenmez)
├── models/best_model.joblib    # uygulamanın kullandığı model
└── .github/workflows/tests.yml # her push ve PR'da testler
```

</details>

<details>
<summary><b>Modüller arası sözleşmeler</b></summary>

Bölümler bu fonksiyon imzaları üzerinden konuşur; biri değişirse diğerleri
de güncellenir.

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

</details>

<details>
<summary><b>Çalışma düzeni</b></summary>

1. `main` dalına doğrudan push yapılmaz; her iş kendi dalında yapılır
   (`feature/<konu>`).
2. Pull request açılır; başka biri inceler ve onaylar.
3. Birleştirmeden önce testler yeşil olmalıdır.

</details>

## Sırada ne var?

- [ ] Çevrimiçi demo (Streamlit Community Cloud); uygulama ve model buna hazır
- [ ] Docker ile tek komutla çalıştırma
- [ ] Telefonla alınmış kayıtlarla ek değerlendirme
