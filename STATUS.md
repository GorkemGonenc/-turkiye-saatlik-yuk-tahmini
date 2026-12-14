# STATUS — kod tarafının tek doğruluk kaynağı

Son güncelleme: 2026-12-14 · Oturum 2/7 tamamlandı

## Oturum 2 — EDA ve ön işleme ✅

**Yapılanlar**
- `src/features.py`: `build_feature_table()` → 43.848 satır, hedef + `imputed` + 30 özellik + `split` + `warmup`.
  - Takvim (21): saat/gün/ay, hafta sonu, sin/cos (saat, gün, yılın günü); `holidays.Turkey` resmî tatil,
    yarım gün (saat ≥ 13), köprü (`data/bridge_days.csv`), birleşik `is_offday`, `is_bayram`,
    `bayram_window` (±3 gün) + `bayram_pre`/`bayram_post`, `is_ramadan`, `offday_lag24`/`offday_lag168`
    (gecikmenin ait olduğu saatin tatil durumu).
  - Gecikme (9): `lag_24/48/72/168/336`, `roll_mean/std_24/168` = `y.shift(24).rolling(w)`.
  - `xy(df, split)` ısınma satırlarını (ilk 336 sa = 14 gün, yalnızca eğitimde) dışarıda bırakır.
- `leakage_test()`: hedef 20 rastgele saatte bozulur → hiçbir özellik 24 sa'ten önce değişmiyor ✅.
- 2019 tatil bayrakları araştırma raporundaki tabloyla birebir aynı ✅ (`check_2019_holidays`).
- `src/viz.py`: ortak stil, **sabit model renkleri** (`MODEL_COLORS`), Türkçe sayı biçimi. Palet CVD doğrulamasından geçti.
- `src/eda.py` (`python -m src.eda`): 5 figür (`results/figures/01–05_*.png`, 300 dpi) + `results/eda_summary.{json,md}`.
  1. Seri ve bölmeler 2016–2020 · 2. Gün tipi saatlik profil · 3. Saat × ay ısı haritası ·
  4. Kurban 2018 bayram etkisi + naive-168 · 5. Otokorelasyon (24/168/336 sa).
- Notebook Bölüm 2 eklendi; `nbconvert` uçtan uca hatasız (~9 sn, CPU).

**EDA bulguları (2016–2018)**
- Bayram günü tüketimi aynı hafta gününün ort. **%70,2**'si (en düşük %64); arife (hafta içi) %82,0;
  tek günlük resmî tatil %88,9; köprü %88,3 (2017-08-28/29 yalnızca %95 → özel sektör idari izne uymuyor);
  bayram öncesi/sonrası 3 gün %96,4; Ramazan günlük enerjiyi değiştirmiyor (%100,9), profili kaydırıyor.
- Cumartesi normal hafta içinin %95,8'i, Pazar %85,6'sı. Hafta içi pik: kış 11:00, yaz 14:00 (klima).
- Otokorelasyon: 24 sa 0,841 · 168 sa 0,844 · 336 sa 0,800 → haftalık gecikme günlük kadar güçlü.
- Naive-168 MAPE Kurban 2018: normal hafta %3,4 → bayram haftası **%42,3** → sonraki hafta %25,7.
  Tatil bayrakları ve `offday_lag*` özellikleri bu yüzden kritik.
- COVID: Nisan–Mayıs 2020 tüketimi 2019'un aynı dönemine göre **−%16,1**.

## Oturum 1 — Repo iskeleti, veri indirme ve doğrulama ✅

- Repo iskeleti, `src/data.py`, notebook Bölüm 1. Mendeley `data_final.csv` SHA-256 resmî özetle aynı.
- **Bulgu:** Mendeley'de gerçekleşen tüketim yok; `est_demand` = EPİAŞ resmî Yük Tahmin Planı (kıyas).
  Hedef: EPİAŞ "Gerçek Zamanlı Tüketim" 2016–2020 yıllık CSV'leri.
- Doğrulama: 43.848/43.848 saat. Yalnızca 2016-03-27 DST gününde 3 saat ham hata → interpolasyon + `imputed=1`.
- Resmî plan vs gerçekleşen MAPE: 2016 %1,56 · 2017 %2,36 · 2018 %2,59 · **2019 %2,89** · 2020 %3,56.

## Kararlar

- Hedef: EPİAŞ Gerçek Zamanlı Tüketim (MWh). Mendeley `est_demand` yalnızca resmî tahmin kıyası.
- Dönem 2016–2020. Bölme: eğitim 2016–2017 · doğrulama 2018 · test 2019 · 2020 COVID stres testi.
  Yeniden eğitim yok. 2021 verisi indirildi ama kullanılmıyor.
- DST: 2016-03-27 tek geçiş; genel `imputed` bayrağı.
- Veri dağıtımı: EPİAŞ CSV'leri (~1,2 MB) atıfla repoda (açık lisans yok; eğitim amaçlı, kaynak gösterilerek).
- Hava verisi yok; kapsam varsayılanları (Aşama 2) geçerli.
- GitHub: https://github.com/GorkemGonenc/-turkiye-saatlik-yuk-tahmini (public; push'u Claude yapıyor).
  Ad başında "-" var; yeniden adlandırılırsa README rozeti ve notebook klon satırı güncellenmeli.
- (Oturum 2) Köprü tablosuna **2016 Ramazan** (07-04 sabah, 07-08 tam gün) eklendi: veride fark edildi, 09.06.2016
  genelgesiyle doğrulandı. 2017–2018 Ramazan ve 2019 Kurban'da uzatma yok (kaynak yok, veride düşüş yok).
- (Oturum 2) EDA ve tasarım kararları yalnızca 2016–2018 ile; test yılı yalnızca genel seri figüründe görünür.
- (Oturum 2) Aylık kutu grafiği yerine saat × ay ısı haritası + otokorelasyon figürü (daha bilgilendirici).
- (Oturum 2) Model renkleri `src/viz.py`'de sabit: LightGBM mavi, resmî plan turuncu, GRU turkuaz, LSTM sarı,
  naive-168 pembe, naive-24 yeşil, gerçekleşen siyah.

## Metrikler

| Model | 2019 MAE (MWh) | 2019 MAPE |
|---|---|---|
| Resmî Yük Tahmin Planı (EPİAŞ) | — | %2,89 |

## Sonraki adım — Oturum 3: Naive taban çizgileri + LightGBM

- `pip install lightgbm`; `src/models.py`: naive-24 (= `lag_24`), naive-168 (= `lag_168`), tek global LightGBM
  (`FEATURE_COLS`, `objective="l1"`, lr 0.05, 31 yaprak, ≤2000 ağaç, 2018'de 100 turluk erken durdurma,
  `random_state=42`, `deterministic=True` doğrula).
- `src/evaluate.py`: MAE/RMSE/MAPE; `results/metrics.csv` (val 2018, test 2019, stres 2020; resmî plan dahil,
  resmî planın NaN saatleri tüm modellerde aynı maskeyle dışarıda).
- Özellik önem figürü (`06_*.png`), notebook Bölüm 3, nbconvert hatasız. Hedef: LightGBM 2019'da naive-168'i
  belirgin geçsin; %1 altı MAPE sızıntı alarmı.
