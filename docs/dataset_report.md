# Veri seti raporu

`data/manifest.csv` dosyasından `python -m soundscape.data.validate` komutuyla üretildi.
Kaynak: TUT Acoustic Scenes 2017, geliştirme veri seti (Zenodo 400515), beş sınıf.

**Kullanılabilir kayıt:** 1521 / 1560

## Sınıflara göre

| Sınıf | Türkçe adı | Kayıt | Kullanılabilir | Kayıt yeri | Dakika |
|---|---|---:|---:|---:|---:|
| `city_center` | Şehir merkezi / cadde | 312 | 312 | 15 | 52.0 |
| `forest_path` | Orman / doğa | 312 | 288 | 18 | 48.0 |
| `home` | Ev | 312 | 312 | 16 | 52.0 |
| `metro_station` | Metro istasyonu | 312 | 297 | 17 | 49.5 |
| `office` | Ofis | 312 | 312 | 13 | 52.0 |

## Dışarıda bırakılan kayıtlar

| Neden | Açıklama | Kayıt |
|---|---|---:|
| `annotated_error` | Veri setinde kayıt hatası işaretli | 39 |

## Resmî katmanlar (kullanılabilir kayıtlar)

Her kayıt, dört resmî DCASE katmanından tam olarak birinde test kaydıdır.

| Katman | `city_center` | `forest_path` | `home` | `metro_station` | `office` |
|---|---:|---:|---:|---:|---:|
| 1 | 78 | 78 | 78 | 78 | 78 |
| 2 | 78 | 65 | 81 | 78 | 78 |
| 3 | 78 | 67 | 75 | 66 | 78 |
| 4 | 78 | 78 | 78 | 75 | 78 |

### Resmî katman listelerindeki düzeltmeler

Birden fazla katmanda listelenen (`resolved_duplicate`) ya da hiçbir katmanda olmayan (`resolved_unlisted`) kayıt yerlerinin bütün kayıtlarına tek bir katman verildi: adaylar arasından kendi sınıfından en az kayıt olan katman.

| Sınıf | Kayıt yeri | Sorun | Verilen katman | Kayıt |
|---|---|---|---:|---:|
| `home` | a036 | resolved_unlisted | 3 | 18 |
| `home` | b031 | resolved_duplicate | 4 | 24 |

## Sızıntı kontrolü

- Birden fazla katmanda görünen kayıt yeri: **0** (0 olmalı)
- Resmî katmanı olmayan kullanılabilir kayıt: 0
