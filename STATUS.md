# STATUS — kod tarafının tek doğruluk kaynağı

Son güncelleme: 2026-12-14 · Oturum 7/7 tamamlandı — proje teslime hazır

## Oturum 6–7 — Rapor, sağlamlık testi ve teslim ✅

**Yapılanlar**
- **Rapor (Oturum 6):** Claude Docs'ta, yönergenin 9 başlıklı şablonuyla, A4'te 5 sayfa:
  https://claude.ai/artifact/Uyffr9XzQEp3wRGLWoKSA2 (özel; paylaşımı kullanıcı yapar). PDF kopyası `report/rapor.pdf`.
  Figürler 01, 04, 08, 09, 11 (sütun genişliğinin %65–70'i) + Tablo 1 (2019 test metrikleri). Tablo `metrics.csv`'den
  yeniden hesaplanıp denetlendi (36/36 hücre aynı); diğer sayılar `error_analysis.md`, `eda_summary.md` ve
  `lgbm_gate.csv` ile karşılaştırıldı.
- **GÖP kapanışı doğrulandı:** teklifler D-1 12:30'a kadar (EPİAŞ GÖP süreçleri sayfası). Resmî Yük Tahmin Planı'nın
  hazırlanma saati yayımlanmıyor.
- **Yeni sağlamlık testi:** `python -m src.models --gate` (~6 sn) → `results/lgbm_gate.csv`; notebook Bölüm 5'in
  sonunda bir hücre. Aynı LightGBM tarifi daha az bilgiyle; erken durdurma yalnızca 2018, model seçimi yok,
  `metrics.csv` değişmedi.

  | Bilgi anı | En yeni veri | 2018 doğr. MAPE | 2019 test MAPE | Resmî plan 2019 | DM p (2019) |
  |---|---|---|---|---|---|
  | `d24` (ana kurgu) | D-1 23:00 | %2,07 | %2,26 | %2,89 | < 0,001 |
  | `gop` (GÖP kapanışı) | D-1 11:00 | %2,51 | %2,88 | %2,89 | 0,93 |
  | `d2` (tutucu) | D-2 23:00 | %2,61 | %2,99 | %2,89 | 0,57 |

  Bulgu: LightGBM'in resmî plana üstünlüğü D-1 12:00–23:00 arasındaki 12 saatlik ek veriden geliyor; GÖP bilgi anında
  resmî planla eşit. Rapor ve README buna göre çerçevelendi.
- **Temiz ortam (Oturum 7):** yeni venv (Python 3.13, pandas 3.1.2, numpy 2.5.5, TF 2.22, Keras 3.16, LightGBM 4.7,
  scikit-learn 1.10, scipy 1.18, holidays 0.110) + üretilmiş sonuçları silinmiş temiz kopya: `nbconvert` uçtan uca
  hatasız, 7,2 dk. Bütün CSV/MD çıktılar commit'tekiyle bayt düzeyinde aynı (`deep_histories.json`'da yalnızca süre
  alanları farklı). PNG'ler yazı tipi rasterleştirmesinden ötürü piksel düzeyinde birkaç px farklı (veri aynı) →
  repodaki figürler korundu.
- **Colab benzeri ortam:** pandas 2.2.3, numpy 2.1.3, TF 2.21, scikit-learn 1.6.1, scipy 1.14, matplotlib 3.10:
  hatasız, 6,7 dk; `metrics.csv` birebir aynı, `predictions.csv` en fazla 0,1 MWh (yazım yuvarlaması), DM p-değerleri
  2·10⁻⁶ içinde. Bu testte scikit-learn'ün zorunlu olduğu görüldü (LightGBM `LGBMRegressor`).
- `requirements.txt` sabitlendi (scikit-learn dahil). Notebook'un Colab hücresi `holidays==0.110` ve `lightgbm==4.7.0`
  kuruyor (Colab'ın eski holidays sürümü tatil bayraklarını değiştirebilirdi).
- README: rapor bağlantısı, bilgi anı bulgusu, `--gate` komutu, ortam notu. CLAUDE.md: `--gate` komutu.

## Oturum 5 — Değerlendirme ve hata analizi ✅

**Yapılanlar**
- `src/analysis.py` (`python -m src.analysis`, ~4 sn): girdi yalnızca `results/predictions.csv` (yeniden eğitim yok);
  gün tipleri takvimden. Maske `metrics.csv` ile aynı; derin modellerde kırılımlar tohum başına → ort. ± std.
  - Figürler: `08_saat_bazli_hata.png` (saat/ufuk, 6 model) · `09_gun_tipi_hata.png` (6 gün tipi, 4 model,
    GRU/LSTM tohum std çubukları) · `10_covid_2020.png` (aylık tüketim değişimi + aylık MAPE) ·
    `11_test_haftalari.png` (a: tipik normal hafta 23–29.12.2019, b: Kurban Bayramı 2019).
  - Tablolar: `error_by_hour.csv`, `error_by_daytype.csv` (2019 + 2018), `error_2020_monthly.csv`,
    `worst_days.csv`, `dm_tests.csv`; özet `results/error_analysis.md` (rapor oturumunun ana girdisi).
- Gün tipleri (gün düzeyinde, öncelik sırasıyla): bayram günü > tatil/arife/köprü > bayram ±3 gün > Cumartesi > Pazar >
  hafta içi. İlk üç normal tip, `metrics.csv` > `normal` ile birebir (ağırlıklı ortalama kontrol edildi).
- Diebold–Mariano: günlük ortalama mutlak yüzde hata kaybı (gün içi bağımlılığı giderir), HLN düzeltmesi,
  Newey–West gecikmesi ⌊T^(1/3)⌋ = 7; GRU/LSTM her tohum çifti için ayrı (`p_value_min`/`p_value_max`; özette en büyük p).
- **Geliştirme denemesi** `python -m src.models --ablation` (~10 sn, yalnızca 2018 doğrulama; ana model ve test
  değişmedi): LightGBM'e `last_obs` (D-1 23:00 gözlemi) ve `last_obs_wow` (D-1 23:00 − D-8 23:00).
  Sızıntı denetimi: her satırdaki değer tam olarak D-1 23:00 gözlemi (assert). → `results/lgbm_ablation.csv`.
- Notebook Bölüm 5; README sonuç tablosu + bulgular + 4 figür; `requirements.txt` + `scipy`;
  `results/figure_catalog.md` (11 figür: ne gösteriyor, ana sayılar, rapor bölümü, öncelik).
- `nbconvert` uçtan uca hatasız (~7,0 dk; bu oturumun CPU'su Oturum 4'tekinden ~1,4× yavaş, derin eğitim süreleri buna göre); `predictions.csv`, `metrics.csv`, `eda_summary.md`
  önceki commit'le bayt düzeyinde aynı (`deep_histories.json`'da yalnızca saniye alanları değişti → eski hâli korundu).

**Bulgular (rapor için)**
- **Anlamlılık:** LightGBM − resmî plan 2019'da −0,63 puan, DM p < 0,001 (normal günlerde −0,77 puan, p < 0,001).
  LightGBM − GRU/LSTM −0,73/−0,68 puan, her tohumda p ≤ 0,001. GRU/LSTM − resmî plan hiçbir tohumda %5 düzeyinde
  anlamlı değil (p 0,05–0,65). Özel günlerde resmî plan LightGBM'den 1,10 puan önde ama 27 günle anlamlı değil (p = 0,34);
  GRU'ya karşı 1,59 puan (p 0,02–0,08).
- **Saat (ufuk):** 00–05 saatlerinde GRU %1,16, LSTM %1,68, LightGBM %1,85, resmî %2,01; 09–15 saatlerinde LightGBM
  %3,06, resmî %4,27, LSTM %4,52, GRU %5,35. Neden: derin modellerin dizisi D-1 23:00'a kadar uzanıyor (ilk saat fiilen
  1 saat ileri), LightGBM'in en yeni gecikmesi `lag_24`. Öğle saatlerinde günün şekli (iş/tatil, klima) belirleyici;
  orada takvim + haftalık gecikmeli ağaç modeli daha iyi. Naive-24 09:00'da %9,9 (hafta içi/sonu geçişleri).
- **Gün tipi (2019 MAPE, LightGBM / resmî / GRU / LSTM):** hafta içi (242 gün) %1,95 / %2,66 / %2,67 / %2,64 ·
  Cumartesi (48) %1,95 / %2,96 · Pazar (48) %2,58 / %3,42 · bayram ±3 gün (9) %2,80 / %3,26 ·
  tatil/arife/köprü (11) %5,40 / %4,57 / %5,88 / %5,37 · **bayram günü (7) %7,42 / %3,88 / %7,40 / %7,52**
  (naive-168 %42,4). Bayram günlerinde LightGBM sapması −1.225 MWh (eksik tahmin), GRU +865 MWh (fazla).
- **En kötü 10 gün (LightGBM):** 5'i Kurban Bayramı 2019 çevresinde. 14.08 (4. gün) −%15,6, 13.08 −%12,0, 12.08 −%7,0
  günlük enerji sapması; 10.08 arife (Cumartesi) +%13,6. Resmî plan aynı günlerde %2,4–3,7. Olası nedenler: (1) eğitimdeki
  iki Kurban Bayramı (2016, 2017; doğrulamada 2018 de) idari izinle 9–10 güne uzatılmıştı, 2019'da uzatma yoktu ve
  tüketim aynı hafta gününün ~%75'i oldu (2016–2018 Kurbanlarında ~%70); (2) bayram bayrağı ile düşük `lag_24`/kayan
  ortalama düşüşü iki kez sayıyor olabilir: hata bayram boyunca gün gün büyüyor (−7 → −12 → −16). Cumartesiye denk gelen
  arifenin eğitimde tek örneği var (24.06.2017). Diğerleri: tatil sonrası ilk iş günü (02.01 −%8,3, 16.07, 15.08;
  `lag_24` tatile denk), 01.01, Ramazan 2019 1. günü (04.06; GRU %19), 08.01 (`lag_168` = 01.01).
- **COVID 2020:** tüketim Nisan −%15,4, Mayıs −%16,7 (2019'a göre, ortalama saatlik yük). Nisan MAPE: LightGBM %7,03,
  resmî %7,67, LSTM %8,10, GRU %10,12. Haziran'da LightGBM %2,68, resmî %3,60; Eylül–Aralık LightGBM %1,3–1,8.
  GRU/LSTM yıl sonuna kadar %2,9–4,6 (seviye değişimine geç uyum, fazla tahmin).
- **Geliştirme denemesi (2018 doğrulama MAPE):** plan %2,08 → +`last_obs` %1,90 → +`last_obs_wow` **%1,86**;
  00–05 saatleri %1,81 → %1,21; özel gün %4,85 → %4,45. En iyi iterasyon 397 → 1.979 (2.000 sınırına yakın).
  Raporda "geliştirme önerisi + doğrulama kanıtı" olarak verilir; test yılına bakılmadı.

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
- (Oturum 5) Gün tipleri 6 sınıf, öncelik: bayram günü > tatil/arife/köprü > bayram ±3 gün > Cumartesi > Pazar > hafta içi.
- (Oturum 5) Bayram haftası figürü Ramazan 2019 yerine **Kurban Bayramı 2019**: LightGBM'in en kötü günleri orada.
  Ramazan 2019 tablolarda (en kötü günler, gün tipi). Tipik hafta veriye dayalı: tam normal haftalar içinde LightGBM
  MAPE'si medyana en yakın hafta (23–29.12.2019).
- (Oturum 5) DM testi günlük kayıpla (HLN + Newey–West); çok tohumlu modellerde tohum çiftleri ayrı test edilir.
- (Oturum 5) LightGBM + en yeni gözlem yalnızca doğrulama denemesi; ana model değişmedi (test analizine bakarak modeli
  değiştirmek test sızıntısı olurdu). Raporda geliştirme önerisi + doğrulama kanıtı.
- (Oturum 5) Hava ablasyonu yapılmadı: literatürdeki katkı 0,1–0,2 puan; doğrulamada 0,22 puan kazandıran en yeni
  gözlem denemesi daha bilgilendirici ve veri indirmesi gerektirmiyor.
- (Oturum 5) 2020 aylık tüketim kıyası ortalama saatlik yükle (29 Şubat 2020 toplam kıyasını bozar).
- (Oturum 5) PNG'ler proje bilgi tabanına araçla yüklenemiyor (yalnızca metin); bilgi tabanına metin çıktılar +
  figür kataloğu konur, PNG'ler GitHub'dan alınır.
- (Oturum 6) Rapor 5 sayfa sınırı için figürler küçültüldü ve metin kısaltıldı; yazı boyutu ve kenar boşluğu değişmedi.
- (Oturum 6) Bilgi anı testi rapora sağlamlık analizi olarak girdi; ana model ve test sonuçları değişmedi.
- (Oturum 7) Final notebook temiz ortamda çıktılarıyla commit edildi; PDF rapor repoda `report/` altında.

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

## Teslim

- **Rapor:** Claude Docs (yukarıdaki bağlantı) · PDF `report/rapor.pdf` · Word ve PDF dışa aktarımları kullanıcıya iletildi.
- **Kod:** https://github.com/GorkemGonenc/-turkiye-saatlik-yuk-tahmini ·
  Colab: https://colab.research.google.com/github/GorkemGonenc/-turkiye-saatlik-yuk-tahmini/blob/main/notebooks/01_forecasting.ipynb
- İsteğe bağlı açık işler: Colab rozetiyle gerçek Colab'da bir kez çalıştırma (Colab benzeri ortamda doğrulandı);
  repo adındaki baştaki "-" (yeniden adlandırılırsa README rozeti, notebook klon satırı ve rapordaki iki bağlantı
  güncellenir); rapor değişirse `report/rapor.pdf` yeniden dışa aktarılır.
