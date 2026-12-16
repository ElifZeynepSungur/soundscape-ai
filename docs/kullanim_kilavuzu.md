# SoundScape AI kullanım kılavuzu

SoundScape AI bir ses kaydını inceleyip kaydın hangi tür ortamda alınmış
olabileceğini tahmin eder: **şehir merkezi / cadde, orman / doğa, ofis, ev,
metro istasyonu**. Aynı zamanda dosyanın bütünlüğünü (SHA-256), teknik
bilgilerini ve düzenlenmiş olabileceğine dair ipuçlarını (adli bulgular)
gösterir.

> Uygulama ortamın **türünü** tahmin eder. Kesin coğrafi konum veya adres
> tespiti yapmaz.

## 1. Uygulamayı başlatma

Bilgisayarınızda Python 3.10 veya üstü kurulu olmalı. Proje klasöründe:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Tarayıcıda http://localhost:8501 açılır. Komutu proje klasöründen
çalıştırın; tema ve yükleme sınırı `.streamlit/config.toml` dosyasından
okunur.

## 2. Sesi verme

Sayfanın üstündeki üç seçenekten birini seçin:

| Seçenek | Ne yapar |
|---|---|
| 📁 **Dosya yükle** | Bilgisayarınızdan bir ses dosyası seçin. |
| 🎙️ **Mikrofonla kaydet** | Mikrofon simgesine tıklayın, kaydı bitirince yeniden tıklayın. Tarayıcı ilk seferde mikrofon izni ister. |
| 🧪 **Örnek sinyal** | Uygulamayı denemek için yapay bir test sinyali (uğultu, cızırtı, ton ve bip sesleri). Gerçek bir ortam kaydı değildir. |

**Desteklenen sesler**

- Biçimler: WAV, MP3, FLAC, OGG. Uzantı listede yoksa dosya seçilemez.
- En az 1 saniye. En iyi sonuç için en az 10 saniye kaydedin: model 10
  saniyelik parçalar üzerinde eğitildi.
- En fazla 200 MB.
- Uzun kayıtlar 10 saniyelik pencerelere bölünür; sonuç pencerelerin
  ortalamasıdır.

Yüklenen dosya yalnızca analiz süresince geçici bir dosyaya yazılır, sonra
silinir.

## 3. Sonuçları okuma

### Özet

En üstteki **sonuç kartı** tahmin edilen ortamı, o ortamın rengi ve
simgesiyle gösterir. Sağdaki halka **güveni**, yani o ortamın olasılığını
verir. Kartın altındaki etiketler durumu özetler: *Net tahmin* ya da
*Belirsiz tahmin*, *Tahmin güvenilir değil*, *Demo modu*, adli uyarı sayısı. Kartın altındaki kutucuklar
kayıt süresini, incelenen pencere sayısını, biçimi, örnekleme hızını, dosya
boyutunu ve tahmin süresini verir. Gerekirse şu uyarılar da çıkar:

| Uyarı | Anlamı |
|---|---|
| ⚠️ **DEMO MODU** | Model dosyası bulunamadı; skorlar rastgeledir. Depodaki model yerindeyse görünmez (bölüm 6). |
| ❓ **Model bu kayıt için emin değil** | En yüksek olasılık %80'in altında ya da ilk iki ortamın farkı 10 puandan az. |
| ❔ **Tanınmayan ses** | Kayıt, modelin eğitildiği kayıtların hiçbirine yeterince benzemiyor. Kartta ortam adı ve yüzde gösterilmez; olasılık grafiği de bu kayıtta güvenilir değildir. İnternetten indirilen ses efektlerinde ve çok yüksek sesli kayıtlarda çıkabilir. |
| 🕵️ **Uyarı var** | Adli analizde en az bir uyarı bulundu; ayrıntısı **Adli analiz** sekmesinde. |

### Sekmeler

**📊 Tahmin.** Her ortamın olasılığı; tahmin edilen ortam kendi rengiyle,
diğerleri gri gösterilir.
Kayıt 10 saniyeden uzunsa **Zaman içinde tahmin** grafiği her pencerenin
sonucunu gösterir: örneğin metrodan sokağa çıkılan bir kayıtta ilk
pencereler metro, sonrakiler cadde çıkabilir. **Tablo olarak göster** aynı
değerleri sayı olarak verir.

**🔊 Ses grafikleri.**
- *Dalga formu*: zamana göre ses şiddeti. Sessiz ortamlarda (ofis, orman)
  dalga küçüktür; eksen kaydın kendi seviyesine göre ölçeklenir.
- *Log-Mel spektrogram*: hangi anda hangi frekansta ne kadar enerji olduğu;
  parlak renk daha güçlü. Trafik ve metro alt frekanslarda, kuş sesi ve
  yaprak hışırtısı üst frekanslarda iz bırakır.
- *MFCC*: modelin kullandığı ses özellikleri; her satır bir katsayı.
  Kırmızı pozitif, mavi negatif değerdir, beyaz sıfıra yakındır.

Grafiklerin üzerine gelince o noktanın değeri görünür; sürükleyerek
yakınlaştırabilir, çift tıklayarak geri dönebilirsiniz.

**🔐 Bütünlük ve metadata.**
- *SHA-256 özeti*: dosyanın parmak izi. Dosyaya hiçbir işlem yapılmadan önce
  hesaplanır. Aynı dosya her zaman aynı özeti verir; tek bir bayt değişse
  özet tamamen değişir. **Özeti kopyala** bölümündeki kopyalama düğmesiyle
  alıp başka bir yerdeki dosyayla karşılaştırabilirsiniz.
- *Teknik bilgiler*: boyut, biçim, kodlama, örnekleme hızı, kanal, süre.
  "Gerçek biçim (dosya imzası)" dosyanın içeriğine bakılarak bulunur;
  uzantıdan farklıysa dosya yeniden adlandırılmış olabilir.
- *Gömülü etiketler*: dosyaya yazılmış sanatçı, yazılım, tarih gibi alanlar.

**🕵️ Adli analiz.** Bulgular kesin kanıt değil, incelenmesi gereken
ipuçlarıdır.

| Bulgu | Ne zaman çıkar |
|---|---|
| Uzantı ile içerik uyuşmuyor | Örneğin `.wav` uzantılı dosyanın içi FLAC. |
| Standart dışı örnekleme hızı | Dosya dönüştürülmüş olabilir. |
| WAV başlığındaki boyut tutmuyor | Dosya kesilmiş ya da sonuna veri eklenmiş olabilir. |
| Düzenleme yazılımı izi | Etiketlerde Audacity, FFmpeg, Adobe gibi bir yazılım adı var. |
| Yayın WAV (bext) kaynağı | Kaydı yapan cihaz, tarih ve saat bilgisi var (bilgi). |
| Kayıplı biçim | MP3 veya OGG: özgün kayıt değil, sıkıştırılmış kopya (bilgi). |
| Yüksek frekansta keskin kesilme | Kayıplı biçimden dönüştürülmüş ya da düşük hızdan yükseltilmiş olabilir. |
| Kırpılma, çok sessiz, çoğu sessiz, DC kayması | Kayıt kalitesi sorunları; tahmini etkileyebilir. |

Altındaki tablolar ses seviyesini, enerjinin hangi frekans bandında
toplandığını ve baskın frekansları gösterir.

**📄 Rapor.** **PDF raporu indir** düğmesi tahmini, olasılık grafiğini,
pencere tablosunu, SHA-256 özetini, teknik bilgileri, adli bulguları ve ses
grafiklerini içeren bir PDF verir. PDF'in ilk sayfasında uygulamadaki sonuç
kartının aynısı bulunur; yazdırmaya ve sunuma hazırdır. **JSON indir** aynı
bilgileri programların okuyabileceği biçimde verir.

## 4. Hata mesajları

| Mesaj | Neden | Ne yapmalı |
|---|---|---|
| Dosya boş | Dosyada hiç veri yok. | Dosyayı yeniden kaydedin veya kopyalayın. |
| Ses dosyası okunamadı | Dosya bozuk ya da ses dosyası değil. | Dosyayı bir oynatıcıda açmayı deneyin; WAV'a çevirip yeniden yükleyin. |
| Kayıt çok kısa: en az 1 saniye olmalı | Kayıt 1 saniyeden kısa. | Daha uzun kaydedin (10 sn ve üstü önerilir). |
| Kayıt tamamen sessiz görünüyor | Sinyal neredeyse sıfır. | Mikrofonun açık ve doğru seçili olduğunu kontrol edin. |
| Ses verisi geçersiz değerler içeriyor | Dosyada sayı olmayan örnekler var. | Dosya bozuk; başka bir kopyasını deneyin. |
| Model dosyası yüklenemedi | Model, koddakinden farklı özelliklerle eğitilmiş. | Modeli güncel kodla yeniden eğitin (bölüm 6). |

Beklenmeyen bir hatada **Teknik ayrıntı** bölümü hatanın kaydını gösterir;
sorunu bildirirken bunu ekleyin.

## 5. Mikrofon kaydı hakkında

Uygulama mikrofonu 44 100 Hz'de kaydeder, eğitim kayıtlarıyla aynı hızda.
Yine de telefon ve dizüstü mikrofonları sesi otomatik yükseltebilir ve
gürültü bastırabilir; bu yüzden mikrofon kayıtlarında sonuçlar eğitim
verisindeki kadar iyi olmayabilir. Kaydederken cihazı sabit tutun ve en az
10 saniye kaydedin.

## 6. Model: eğitim ve sonuçlar

Depoda eğitilmiş bir SVM modeli var (`models/best_model.joblib`); uygulama
onu kendiliğinden kullanır. Kenar çubuğundaki **Model** bölümü modelin adını
ve test doğruluğunu, **Modelin başarısı** açılır kutusu da her ortamı ne
kadar doğru bildiğini gösterir.

Modeli yeniden eğitmek için `data/features/features.npz` gerekir:

```powershell
python -m soundscape.models.train
```

Komut iki modeli (SVM, Random Forest) karşılaştırır, kazananı kaydeder ve
`docs/sonuclar/` klasörüne karşılaştırma tablosunu, karışıklık matrisini ve
yanlış tahmin edilen dosyaları yazar. Önerdiği düşük güven eşiklerini
yazdırır; bunlar `src/soundscape/config.py` içinde elle güncellenir. Uygulama
yeni modeli yeniden başlatmadan kullanır.

Model, koddaki özellik sürümüyle (`FEATURE_VERSION`) eğitilmemişse yüklenmez
ve kenar çubuğunda hata gösterilir. scikit-learn sürümü `requirements.txt`
içinde sabittir; modeli aynı sürümle eğitin.

## 7. İnternette yayınlama (Streamlit Community Cloud)

Uygulama ücretsiz Streamlit Community Cloud'da yayınlanmaya hazırdır:
`requirements.txt` ve `.streamlit/config.toml` depoda, ek sistem paketi
gerekmez.

1. https://share.streamlit.io adresine GitHub hesabıyla girin.
2. **Create app** → **Deploy a public app from GitHub**.
3. Depo: `ElifZeynepSungur/soundscape-ai`, dal: `main`, ana dosya:
   `app/streamlit_app.py`.
4. **Advanced settings** içinde Python sürümü olarak 3.12'yi seçin.
5. **Deploy**. İlk kurulum birkaç dakika sürer.

Dikkat edilecekler:

- Eğitilmiş model (`models/best_model.joblib`) depoda olduğu için yayındaki
  uygulama gerçek tahmin yapar. Model yeniden eğitilip ana dala
  birleştirilince yayındaki uygulama da yeni modeli kullanır.
- Yayındaki uygulamaya yüklenen dosyalar Streamlit'in sunucusunda işlenir.
  Kişisel veya gizli kayıtları yayındaki uygulamaya yüklemeyin; bunun için
  uygulamayı kendi bilgisayarınızda çalıştırın.
- Ana dala her birleştirmeden sonra yayındaki uygulama kendiliğinden
  güncellenir.
