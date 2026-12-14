# Veri

Bu klasördeki ham dosyalar değiştirilmeden saklanır. Tüm temizleme `src/data.py` içinde, kodla yapılır.
Doğrulama: `python -m src.data` → `results/data_validation.md` / `.json`.

## 1. Hedef: EPİAŞ Gerçek Zamanlı Tüketim — `raw/epias/gercek_zamanli_tuketim_YYYY.csv`

- **Kaynak:** EPİAŞ Şeffaflık Platformu, Elektrik → Tüketim → Gerçek Zamanlı Tüketim
  (https://seffaflik.epias.com.tr), kullanıcı girişiyle yıllık CSV dışa aktarımı, indirme 2026-12-14.
- **Tanım:** Türkiye ulusal saatlik gerçekleşen elektrik tüketimi (MWh), TEİAŞ kaynaklı.
- **Kapsam:** 2016-01-01 00:00 – 2020-12-31 23:00, yerel saat. Platformda seri 31.12.2015'te başlıyor,
  bu yüzden 2015 yok.
- **Biçim:** `Tarih;Saat;Tüketim Miktarı(MWh)`, `gg.aa.yyyy`, binlik ayırıcı `.`, ondalık `,`,
  UTF-8 (çift BOM), CRLF.
- **Lisans/atıf:** Platform açık bir lisans belirtmiyor; veri kamuya açık yayımlanıyor ve burada yalnızca
  eğitim amaçlı, kaynak gösterilerek yeniden dağıtılıyor. EPİAŞ, veri paylaşan kurumlardan gelen verinin
  doğruluğundan sorumlu olmadığını belirtir. Atıf: *"Kaynak: EPİAŞ Şeffaflık Platformu, Gerçek Zamanlı
  Tüketim."*

| Dosya | SHA-256 |
|---|---|
| gercek_zamanli_tuketim_2016.csv | `57dc849667e41871042f482a0637d52eaf00035d4c6a02bc06cb30ad4a772431` |
| gercek_zamanli_tuketim_2017.csv | `844f5a0ff1c7f0282d1f8d9cc515e31d9c3baefd972eb6374a40280e7373b324` |
| gercek_zamanli_tuketim_2018.csv | `aa7abbc49beed81272a4bb8b8a572bbe4d43f948a6bb0735ec536d309bf071c1` |
| gercek_zamanli_tuketim_2019.csv | `9418520cb18e55ec0ed08ba132e93fadf7c614489868cd1d3fec651dcb20c006` |
| gercek_zamanli_tuketim_2020.csv | `bfa78e7436836da0b6f8afb3e1e670baef100c5b13f25297a0bf25f32c6c39f7` |

**Bilinen ham veri sorunları (yalnızca 2016-03-27, son yaz saati geçişi):** 02:00 = 0, 03:00 iki kez
(aynı değer), 04:00 yok. Temiz seride bu 3 saat doğrusal interpolasyonla dolduruluyor ve `imputed=1`
ile işaretleniyor. Başka eksik, tekrar veya sıfır yok: 43.848 / 43.848 saat.

## 2. Kıyas: Mendeley "Turkish electricity data" — `raw/data_final.csv`

- **Atıf:** Kurucu, G. (2024). *Turkish electricity data*. Mendeley Data, V1. doi:10.17632/7z3fndwnjv.1.
  Lisans: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Özgün kaynak: EPİAŞ Şeffaflık Platformu.
- **Bütünlük:** SHA-256 `6547764b76561faccd9a6297344d5fbfe4807cbfe1565adc0eee1c34babf3c7d`, Mendeley API'nin
  yayımladığı özetle birebir aynı. 11.247.215 bayt, 52.604 satır (2015–2020).
- **Kullanım:** yalnızca `est_demand` sütunu, **resmî gün öncesi Yük Tahmin Planı** olarak kıyas modelidir.
  Hedef olarak kullanılmaz, çünkü gerçekleşen tüketim değildir: 2015–2019'da değerlerin %100'ü 100 MWh'in
  katı ve yaz saatinde tekrarlı saat toplanmış (2015-11-08 03:00 = 45.700). `total` sütunu `*_market`
  sütunlarının toplamı (piyasa üretim programı) ve kullanılmıyor.
- **Değişiklikler (CC BY gereği):** `est_demand ≤ 0` olan 4 tam gün (2016-03-26, 2016-04-02, 2016-06-11,
  2017-04-20) ve DST'de eksik 2 saat kıyas dışında bırakılıyor; bu seri doldurulmuyor.

| Sütun grubu | Açıklama | Projede |
|---|---|---|
| `Datetime`, `date`, `time` | Yerel saat damgası | zaman ekseni |
| `est_demand` | Resmî yük tahmin planı (MWh) | **kıyas** |
| `total`, `*_market` | Kaynak bazında piyasa üretim programı (MWh) | kullanılmıyor |
| `total_resm`, `*_resm` | YEKDEM yenilenebilir üretim (MWh) | kullanılmıyor |
| `MCP_TL/USD/EUR` | Gün öncesi piyasa takas fiyatı | kullanılmıyor |

## 3. Tatil takvimi — `holidays` paketi + `bridge_days.csv`

- **Resmî tatil ve yarım gün:** `holidays.Turkey(categories=("public",))` ve `("half_day",)` (paket v0.110, MIT).
  Yarım gün (arife, 28 Ekim) yalnızca saat ≥ 13 için işaretlenir. 2019 test yılı tarihleri araştırma
  raporundaki tabloyla birebir doğrulandı.
- **Köprü (idari izin) günleri:** `bridge_days.csv` elle derlendi; `holidays` paketinde yok. Sütunlar:
  `date`, `scope` (`full` = tam gün, `morning` = saat < 13; öğleden sonrası zaten yarım gün tatil), `event`,
  `source` (basın haberi). Tümü bayramdan haftalar önce ilan edildi; tahmin anında bilinen bilgidir.
  2016 Ramazan satırları Oturum 2'de veriden fark edildi (8 Temmuz tüketimi aynı hafta gününün %79'u) ve
  9 Haziran 2016 genelgesiyle doğrulandı. Kaynak bulunamayan uzatmaları (2017–2018 Ramazan, 2019 Kurban)
  `bayram_window` (±3 gün) özelliği yakalar; veride de belirgin bir düşüş yok.
- **Ramazan ayı:** başlangıçlar `src/features.py` içinde (Diyanet; Ümmülkurâ takvimiyle çapraz kontrol),
  bitiş = Ramazan Bayramı'nın 1. gününden önceki gün.
