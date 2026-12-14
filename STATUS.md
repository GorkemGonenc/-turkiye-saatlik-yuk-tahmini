# STATUS — kod tarafının tek doğruluk kaynağı

Son güncelleme: 2026-12-14 · Oturum 4/7 tamamlandı

## Oturum 4 — GRU ve LSTM ✅

**Yapılanlar**
- `src/deep.py` (`python -m src.deep`): günlük örnekler (D günü 00:00 orijini; eğitim 724, doğrulama 365, test 365,
  stres 366 gün). Dizi girdisi D-7 00:00 … D-1 23:00 (168 sa × 6 kanal: ölçekli yük, saat/gün sin-cos, tatil bayrağı);
  hedef günün önceden bilinen 40 değerlik takvim vektörü (24 saatlik tatil bayrağı, gün one-hot, yılın günü sin/cos,
  bayram/öncesi/sonrası, Ramazan, resmî tatil, arife, köprü). `(168,6) → GRU|LSTM(64) → Dropout(0,2) → concat → Dense(24)`.
  Huber, Adam 1e-3, batch 64, ≤100 epoch, `EarlyStopping(patience=8, restore_best_weights=True)` 2018'de.
  Ölçek yalnızca 2016–2017 eğitim saatlerinden. Parametre: GRU 16.344, LSTM 20.696. Tohumlar 42/43/44.
- Sızıntı denetimi: her örnekte girdinin son saati < hedef günün 00:00'ı (assert).
- **Tekrarlanabilirlik:** `set_random_seed` + `enable_op_determinism`; aynı tohumla iki eğitim birebir aynı
  (`check_reproducible`), ayrıca iki ayrı süreçte `metrics.csv` ve `predictions.csv` bayt düzeyinde aynı ✅.
- **Ablasyon** (`python -m src.deep --ablation`, ≈20 dk, yalnızca 2018 doğrulama MAPE'si; test seçimde kullanılmadı):

  | Yapılandırma | GRU | LSTM | Ortalama |
  |---|---|---|---|
  | **plan** (seçilen) | %2,65 ± 0,26 | %2,72 ± 0,10 | **%2,68** |
  | `level_norm` (pencere seviyesi normalizasyonu) | %2,91 ± 0,32 | %2,50 ± 0,12 | %2,71 |
  | `reduce_lr` (ReduceLROnPlateau) | %3,00 ± 0,21 | %2,78 ± 0,04 | %2,89 |
  | ikisi birlikte | %3,06 ± 0,06 | %2,69 ± 0,18 | %2,87 |

  İki aileye tek yapılandırma uygulamak için ortalaması en iyi olan plan korundu. `level_norm` yalnızca LSTM'i iyileştiriyor.
- `07_egitim_egrileri.png` (tohum başına eğitim/doğrulama Huber kaybı, en iyi epoch), `results/deep_histories.json`,
  `results/deep_ablation.csv`. Notebook Bölüm 4; `nbconvert` uçtan uca hatasız (~4,6 dk, 2 çekirdek CPU).
- Notebook temizliği: TensorFlow C++ günlükleri (`TF_CPP_MIN_LOG_LEVEL=3`, içe aktarmada stderr susturma) ve `predict()`
  yeniden izleme uyarısı (doğrudan model çağrısı) giderildi; çıktıda stderr yok.

**Bulgular**
- 2019 test MAPE: GRU **%2,99 ± 0,28**, LSTM **%2,94 ± 0,12** → resmî planla (%2,89) başa baş, LightGBM'in (%2,26) gerisinde.
  Literatürdeki beklentiyle uyumlu (tablo verisinde gradyan artırma ≥ RNN). Tohum ortalaması tahmin (topluluk) GRU %2,91, LSTM %2,90.
- Normal gün: GRU %2,79, LSTM %2,75 (LightGBM %2,04); özel gün: GRU %5,54, LSTM %5,34 (resmî %3,96).
- GRU tohum varyansı yüksek (test %2,71 / %3,02 / %3,26): 724 günlük örnek küçük, doğrulama kaybı gürültülü plato yapıyor;
  42 tohumu 100 epoch sınırında (en iyi epoch 97).
- 2020 stres: GRU %4,39, LSTM %4,26 (LightGBM %2,94, resmî %3,56). Nisan 2020 GRU %10,1, LSTM %8,1; sapma GRU +646 MWh
  → derin modeller COVID seviye düşüşüne geç uyum sağlıyor (fazla tahmin). LightGBM kayan ortalamalarla daha hızlı uyuyor.
- Sapma (2019): GRU +262 MWh, LSTM +1 MWh, LightGBM −92 MWh.

## Oturum 3 — Naive taban çizgileri + LightGBM ✅

**Yapılanlar**
- `src/models.py` (`python -m src.models`): naive-24 (= `lag_24`), naive-168 (= `lag_168`), tek global LightGBM
  (30 özellik, `objective="l1"`, lr 0.05, 31 yaprak, ≤2000 ağaç, 2018'de 100 turluk erken durdurma,
  `random_state=42`, `deterministic=True` + `force_row_wise=True`). En iyi iterasyon **397**.
  İkinci eğitim birebir aynı tahmini veriyor (`check_determinism`) ✅. LightGBM 4.7'nin `eval_X/eval_y`
  değişikliği sürüm kontrolüyle karşılandı (Colab'daki eski sürümde `eval_set`).
- `src/evaluate.py`: `results/predictions.csv` (2018/2019/2020 saatleri; gerçekleşen, resmî plan, `normal_day`,
  model sütunları; her oturum kendi sütunlarını ekler) → `results/metrics.csv`
  (bölme × alt küme [`all`/`normal`/`special`] × model; MAE, RMSE, MAPE, sapma; çok tohumlu modellerde ort. ± std).
  Resmî planın eksik saatleri tüm modellerde aynı maskeyle dışarıda (2018–2020'de eksik yok).
- `src/figures.py`: model figürleri; `06_ozellik_onemi.png` (kazanç, ilk 15 + diğerleri).
- Notebook Bölüm 3; `nbconvert` uçtan uca hatasız (~8,5 sn, CPU). Sızıntı alarmı yok.

**Bulgular**
- 2019 testinde LightGBM MAPE **%2,26**: resmî planı (%2,89) %22, naive-168'i (%5,42) %58 geride bırakıyor.
- Normal günlerde LightGBM %2,04 (resmî %2,81) → sağduyu aralığında (%1,5–3,5), sızıntı alarmı yok.
- **Özel günlerde resmî plan daha iyi:** LightGBM %5,05, resmî %3,96, naive-168 %19,8. Tatil bayrakları
  naive-168'in bayram çöküşünü büyük ölçüde kapatıyor ama operatörün tatil bilgisini yenemiyor → hata analizinin ana konusu.
- 2020 stres: LightGBM %2,94, resmî %3,56. Nisan–Mayıs 2020 tüm modellerde %6–8 (COVID); LightGBM Haziran'dan sonra toparlanıyor.
- Önem (kazanç): `lag_168` %41,5, `lag_24` %14,4, `lag_336` %5,9, haftanın günü %5,8. Tatil bayrakları seyrek
  olduğu için kazançta küçük görünüyor; etkileri özel gün hatasında ölçülür.
- Aylık MAPE en düşük Ekim'de (2019 %1,28, 2018 %1,65): mevsim geçişi kararlı.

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
- (Oturum 3) Tahminler tek dosyada: `results/predictions.csv` (2018–2020, tüm modeller). Plandaki
  `predictions_test.csv` yerine bu dosya kullanılır; Oturum 5 kırılımları buradan üretir.
- (Oturum 3) `metrics.csv` alt kümeleri: `all`, `normal`, `special` (= tatil, arife, köprü, bayram ±3 gün; gün düzeyinde).
- (Oturum 3) GRU/LSTM ayrı modülde (`src/deep.py`): TensorFlow içe aktarımı LightGBM akışını yavaşlatmasın.
- (Oturum 4) GRU/LSTM yapılandırması: plan korundu (ablasyon, yalnızca 2018 doğrulama; `results/deep_ablation.csv`).
  Raporda ablasyon tablosu "geliştirme denemeleri" olarak verilir.
- (Oturum 4) Derin modellerde metrikler tohum başına hesaplanıp ort. ± std verilir; Oturum 5 kırılımları da bu şekilde
  (tohum ortalaması topluluk tahmini yalnızca not).

## Metrikler

Kaynak: `results/metrics.csv` (`python -m src.models`, `python -m src.deep`). 2019'da 8.760 kıyas saati.

| Model | 2018 doğr. MAPE | 2019 MAE (MWh) | 2019 RMSE | 2019 MAPE | 2019 normal gün | 2019 özel gün | 2020 stres MAPE |
|---|---|---|---|---|---|---|---|
| Naive-24 (dün) | %5,73 | 1.869 | 2.878 | %5,76 | %5,51 | %8,99 | %5,92 |
| Naive-168 (geçen hafta) | %4,68 | 1.754 | 2.883 | %5,42 | %4,27 | %19,80 | %5,18 |
| Resmî plan (EPİAŞ) | %2,59 | 979 | 1.392 | %2,89 | %2,81 | %3,96 | %3,56 |
| LightGBM | %2,07 | 748 | 1.088 | %2,26 | %2,04 | %5,05 | %2,94 |
| GRU (3 tohum) | %2,64 | 992 | 1.389 | %2,99 ± 0,28 | %2,79 | %5,54 | %4,39 |
| LSTM (3 tohum) | %2,72 | 973 | 1.287 | %2,94 ± 0,12 | %2,75 | %5,34 | %4,26 |

## Sonraki adım — Oturum 5: Değerlendirme ve hata analizi

- `src/analysis.py` (`python -m src.analysis`), girdi yalnızca `results/predictions.csv` (yeniden eğitim yok):
  saat/ufuk MAPE eğrisi (6 model), gün tipi (hafta içi / Cumartesi / Pazar / tatil-köprü-arife / bayram ±3),
  2020 aylık MAPE, 2019 test haftası gerçek–tahmin (normal hafta + Ramazan Bayramı 2019 haftası) figürleri;
  en kötü 10 gün tablosu; isteğe bağlı LightGBM–resmî plan ve LightGBM–GRU Diebold–Mariano testi.
- README sonuç tablosu; `metrics.csv`, `eda_summary.md` ve rapor figürleri proje bilgi tabanına yüklenir.
- İsteğe bağlı (zaman kalırsa): hava ablasyonu (Open-Meteo, t−24).
