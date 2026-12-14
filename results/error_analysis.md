# Hata analizi özeti (Oturum 5)

Kaynak: `results/predictions.csv` (yeniden eğitim yok), `python -m src.analysis`. Derin modeller tohum başına hesaplanıp ortalandı. Ayrıntılı tablolar: `error_by_hour.csv`, `error_by_daytype.csv`, `error_2020_monthly.csv`, `worst_days.csv`, `dm_tests.csv`.

## Saat (ufuk) kırılımı, 2019 test MAPE

| Saatler | Naive-24 (dün) | Naive-168 (geçen hafta) | Resmî plan (EPİAŞ) | LightGBM | GRU | LSTM |
|---|---|---|---|---|---|---|
| 00–05 (ufuk 1–6 sa) | %3,20 | %4,20 | %2,01 | %1,85 | %1,16 | %1,68 |
| 09–15 (ufuk 10–16 sa) | %8,70 | %7,23 | %4,27 | %3,06 | %5,35 | %4,52 |
| Tüm gün | %5,76 | %5,42 | %2,89 | %2,26 | %2,99 | %2,94 |

## Gün tipi kırılımı, 2019 test MAPE

İlk üç tip normal günlerdir (`metrics.csv` > `normal`); son üçü özel günlerdir. *Bayram ±3 gün* = bayram penceresindeki tatil olmayan günler; arife ve köprüler *Tatil, arife, köprü* tipinde.

| Gün tipi | Naive-24 (dün) | Naive-168 (geçen hafta) | Resmî plan (EPİAŞ) | LightGBM | GRU | LSTM |
|---|---|---|---|---|---|---|
| Hafta içi (242 gün) | %4,33 | %4,43 | %2,66 | %1,95 | %2,67 | %2,64 |
| Cumartesi (48 gün) | %4,97 | %3,76 | %2,96 | %1,95 | %2,70 | %2,69 |
| Pazar (48 gün) | %11,98 | %4,00 | %3,42 | %2,58 | %3,48 | %3,38 |
| Bayram ±3 gün (9 gün) | %5,80 | %6,42 | %3,26 | %2,80 | %3,69 | %3,60 |
| Tatil, arife, köprü (11 gün) | %11,30 | %16,34 | %4,57 | %5,40 | %5,88 | %5,37 |
| Bayram günü (7 gün) | %9,44 | %42,44 | %3,88 | %7,42 | %7,40 | %7,52 |

Ortalama sapma (tahmin − gerçekleşen, MWh): pozitif = fazla tahmin.

| Gün tipi | Resmî plan (EPİAŞ) | LightGBM | GRU | LSTM |
|---|---|---|---|---|
| Hafta içi (242 gün) | −89 | −151 | 147 | −104 |
| Cumartesi (48 gün) | −179 | 11 | 374 | 161 |
| Pazar (48 gün) | −93 | 26 | 539 | 262 |
| Bayram ±3 gün (9 gün) | 584 | 91 | 316 | −101 |
| Tatil, arife, köprü (11 gün) | 568 | 826 | 681 | 440 |
| Bayram günü (7 gün) | −94 | −1.225 | 865 | 186 |

## 2020 COVID stres testi, aylık MAPE

| 2020 ayı | Tüketim (2019'a göre) | Naive-24 (dün) | Naive-168 (geçen hafta) | Resmî plan (EPİAŞ) | LightGBM | GRU | LSTM |
|---|---|---|---|---|---|---|---|
| Oca | +%3,2 | %6,37 | %4,17 | %2,31 | %2,41 | %2,52 | %2,76 |
| Şub | +%3,4 | %5,62 | %3,26 | %2,44 | %1,92 | %2,77 | %2,84 |
| Mar | −%0,2 | %6,28 | %5,27 | %3,82 | %2,79 | %4,11 | %4,14 |
| Nis | −%15,4 | %6,27 | %7,10 | %7,67 | %7,03 | %10,12 | %8,10 |
| May | −%16,7 | %7,95 | %10,41 | %6,65 | %6,36 | %9,23 | %8,49 |
| Haz | −%2,2 | %5,66 | %6,63 | %3,60 | %2,68 | %3,49 | %3,12 |
| Tem | −%2,7 | %5,94 | %6,33 | %3,12 | %2,53 | %3,71 | %3,95 |
| Ağu | +%3,5 | %5,31 | %7,34 | %2,91 | %3,12 | %3,74 | %4,55 |
| Eyl | +%8,7 | %5,19 | %3,33 | %2,79 | %1,79 | %3,33 | %3,29 |
| Eki | +%5,0 | %5,17 | %2,65 | %2,72 | %1,28 | %3,36 | %3,25 |
| Kas | +%5,7 | %5,91 | %3,45 | %2,44 | %1,58 | %3,38 | %3,44 |
| Ara | +%3,2 | %5,29 | %2,07 | %2,27 | %1,75 | %2,92 | %3,08 |

## 2019'da LightGBM'in en kötü 10 günü (günlük MAPE)

| Tarih | Gün | Neden | Gerçekleşen (GWh) | LightGBM enerji sapması | LightGBM | Resmî | GRU | LSTM |
|---|---|---|---|---|---|---|---|---|
| 2019-08-14 | Çar | 4. bayram günü | 722,8 | −%15,6 | %15,14 | %3,65 | %4,21 | %8,23 |
| 2019-08-10 | Cmt | Arife (yarım gün) | 746,9 | +%13,6 | %13,85 | %3,29 | %8,59 | %7,78 |
| 2019-08-13 | Sal | 3. bayram günü | 684,7 | −%12,0 | %11,50 | %2,60 | %6,53 | %7,58 |
| 2019-01-02 | Çar | Tatil sonrası ilk iş günü | 828,4 | −%8,3 | %8,30 | %2,98 | %7,72 | %6,29 |
| 2019-06-04 | Sal | 1. bayram günü | 529,7 | +%4,9 | %8,11 | %5,72 | %19,03 | %12,59 |
| 2019-01-01 | Sal | Resmî tatil / köprü | 678,4 | +%4,3 | %7,92 | %2,19 | %6,76 | %6,76 |
| 2019-08-15 | Per | Tatil sonrası ilk iş günü | 842,4 | −%2,0 | %7,58 | %2,10 | %4,74 | %5,44 |
| 2019-07-16 | Sal | Tatil sonrası ilk iş günü | 899,3 | −%2,6 | %7,05 | %2,87 | %7,18 | %5,99 |
| 2019-08-12 | Pzt | 2. bayram günü | 656,0 | −%7,0 | %6,81 | %2,41 | %6,97 | %7,14 |
| 2019-01-08 | Sal | Geçen hafta aynı gün tatil (lag_168) | 892,3 | −%6,5 | %6,51 | %3,82 | %2,15 | %2,29 |

## Diebold–Mariano testleri (2019 test)

Kayıp = günlük ortalama mutlak yüzde hata; HLN düzeltmeli DM, Newey–West gecikmesi ⌊T^(1/3)⌋. Negatif fark/DM = A daha isabetli. GRU/LSTM her tohum için ayrı test edildi; en büyük p verildi.

| Karşılaştırma (A − B) | Alt küme | Gün | MAPE farkı (puan) | DM | p (en büyük) |
|---|---|---|---|---|---|
| LightGBM − Resmî plan (EPİAŞ) | all | 365 | −0,63 | −3,83 | < 0,001 |
| LightGBM − Resmî plan (EPİAŞ) | normal | 338 | −0,77 | −6,37 | < 0,001 |
| LightGBM − Resmî plan (EPİAŞ) | special | 27 | 1,10 | 0,97 | 0,341 |
| LightGBM − GRU | all | 365 | −0,73 | −4,98 | 0,001 |
| LightGBM − GRU | normal | 338 | −0,75 | −6,41 | < 0,001 |
| LightGBM − GRU | special | 27 | −0,49 | −0,43 | 0,901 |
| LightGBM − LSTM | all | 365 | −0,68 | −5,10 | < 0,001 |
| LightGBM − LSTM | normal | 338 | −0,71 | −6,11 | < 0,001 |
| LightGBM − LSTM | special | 27 | −0,29 | −0,31 | 0,952 |
| GRU − Resmî plan (EPİAŞ) | all | 365 | 0,10 | 0,47 | 0,500 |
| GRU − Resmî plan (EPİAŞ) | normal | 338 | −0,02 | −0,16 | 0,991 |
| GRU − Resmî plan (EPİAŞ) | special | 27 | 1,59 | 2,09 | 0,077 |
| LSTM − Resmî plan (EPİAŞ) | all | 365 | 0,05 | 0,28 | 0,646 |
| LSTM − Resmî plan (EPİAŞ) | normal | 338 | −0,05 | −0,33 | 0,972 |
| LSTM − Resmî plan (EPİAŞ) | special | 27 | 1,38 | 1,75 | 0,171 |

Tipik normal hafta (figür 11a): 2019-12-23 haftası, LightGBM MAPE %1,96 (tamamen normal 2019 haftalarının medyanı %1,96).

## Geliştirme denemesi: LightGBM + en yeni gözlem (yalnızca 2018 doğrulama)

Hipotez saat kırılımından doğdu; ana model değişmedi, test yılı bu karşılaştırmada kullanılmadı. `last_obs` = D-1 23:00 gözlemi, `wow` = D-1 23:00 − D-8 23:00.

| Yapılandırma | Özellik | En iyi iterasyon | Doğr. MAPE | Normal gün | Özel gün | 00–05 | 09–15 |
|---|---|---|---|---|---|---|---|
| plan | 30 | 397 | %2,08 | %1,85 | %4,85 | %1,81 | %2,60 |
| +last_obs | 31 | 1298 | %1,90 | %1,69 | %4,57 | %1,46 | %2,54 |
| +last_obs+wow | 32 | 1979 | %1,86 | %1,65 | %4,45 | %1,21 | %2,61 |
