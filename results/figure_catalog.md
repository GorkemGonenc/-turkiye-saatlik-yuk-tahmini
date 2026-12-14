# Figür kataloğu

Tüm figürler `results/figures/`, 300 dpi, 6,5 inç genişlik. Model renkleri bütün figürlerde aynı: LightGBM mavi,
resmî plan turuncu, GRU turkuaz, LSTM sarı, naive-168 pembe, naive-24 yeşil, gerçekleşen siyah.
Ham dosya adresi: `https://raw.githubusercontent.com/GorkemGonenc/-turkiye-saatlik-yuk-tahmini/main/results/figures/<dosya>`

**Rapor için öneri (3–5 sayfa):** çekirdek beşli 01, 04, 08, 09, 11; yer kalırsa 10. 02, 03, 05, 06, 07 ek
olarak ya da yalnızca metinde sayı olarak kullanılabilir.

| # | Dosya | Ne gösteriyor | Ana sayılar | Rapor bölümü | Öncelik |
|---|---|---|---|---|---|
| 01 | `01_seri_ve_bolmeler.png` | 2016–2020 günlük tüketim; eğitim / doğrulama / test / 2020 stres bölmeleri gölgeli | Yıllık 275–292 TWh; Nisan–Mayıs 2020 −%16,1 | 3 Veri seti / 4 Veri analizi | Çekirdek |
| 02 | `02_gun_tipi_profili.png` | Hafta içi, Cumartesi, Pazar ve bayram günü ortalama saatlik profilleri (2016–2018) | Cumartesi %95,8, Pazar %85,6, bayram %70,2 (aynı hafta gününe göre); hafta içi pik kış 11:00, yaz 14:00 | 4 Veri analizi | İsteğe bağlı |
| 03 | `03_saat_ay_isi_haritasi.png` | Saat × ay ortalama yük ısı haritası (2016–2018) | Pik saati mevsime göre kayıyor: hafta içi kış 11:00, yaz 14:00 | 4 Veri analizi | Ek |
| 04 | `04_bayram_etkisi_kurban2018.png` | Kurban Bayramı 2018: gerçekleşen ve "geçen hafta aynı saat" (naive-168) | Naive-168 MAPE: normal hafta %3,4 → bayram haftası %42,3 → sonraki hafta %25,7 | 4 Veri analizi (tatil özelliklerinin gerekçesi) | Çekirdek |
| 05 | `05_otokorelasyon.png` | Otokorelasyon, 1–400 saat | 24 sa 0,841 · 168 sa 0,844 · 336 sa 0,800 | 4 Veri analizi / 5 Model (gecikme seçimi) | Ek |
| 06 | `06_ozellik_onemi.png` | LightGBM kazanç önemi, ilk 15 özellik | `lag_168` %41,5, `lag_24` %14,4, `lag_336` %5,9, haftanın günü %5,8 | 7 Değerlendirme / 5 Model | İsteğe bağlı |
| 07 | `07_egitim_egrileri.png` | GRU ve LSTM eğitim/doğrulama Huber kaybı, 3 tohum, en iyi epoch | GRU s42 en iyi epoch 97 (100 sınırı); erken durdurma çalışıyor | 6 Eğitim | İsteğe bağlı |
| 08 | `08_saat_bazli_hata.png` | 2019 test MAPE'si hedef saate (= ufuk − 1) göre, 6 model | 00–05: GRU %1,16, LightGBM %1,85, resmî %2,01 · 09–15: LightGBM %3,06, resmî %4,27, LSTM %4,52, GRU %5,35 | 7 Değerlendirme | Çekirdek |
| 09 | `09_gun_tipi_hata.png` | 2019 test MAPE'si 6 gün tipinde, 4 model (GRU/LSTM tohum std çubuğu) | Hafta içi LightGBM %1,95 / resmî %2,66 · bayram günü LightGBM %7,42 / resmî %3,88 | 8 Hata analizi | Çekirdek |
| 10 | `10_covid_2020.png` | Üst: aylık tüketim değişimi (2019'a göre); alt: 2020 aylık MAPE, 5 model | Nisan −%15,4, Mayıs −%16,7; Nisan MAPE LightGBM %7,03, resmî %7,67, GRU %10,12; Haziran LightGBM %2,68 | 8 Hata analizi (stres testi) | Yer kalırsa |
| 11 | `11_test_haftalari.png` | Gerçek–tahmin: a) tipik normal hafta 23–29.12.2019; b) Kurban Bayramı 2019 (07–18.08) | a) LightGBM %1,96, resmî %2,97 · b) LightGBM %6,13, resmî %2,97; arife +%13,6, bayramın 4. günü −%15,6 | 8 Hata analizi | Çekirdek |

Sayıların kaynakları: `results/eda_summary.md`, `results/metrics.csv`, `results/error_analysis.md`.
