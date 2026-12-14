# Türkiye saatlik elektrik tüketiminin gün öncesi tahmini

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GorkemGonenc/-turkiye-saatlik-yuk-tahmini/blob/main/notebooks/01_forecasting.ipynb)

Türkiye'nin ulusal saatlik elektrik tüketimini (MWh) bir gün önceden, 24 saat için tahmin eden bir
makine/derin öğrenme projesi. Modeller sırasıyla naive-24 ve naive-168 taban çizgileri, LightGBM,
GRU (ana derin model) ve LSTM. Sonuçlar EPİAŞ'ın **resmî Yük Tahmin Planı** ile de karşılaştırılıyor.

**Proje raporu (5 sayfa):** [`report/rapor.pdf`](report/rapor.pdf)

## Kurgu

- **Tahmin anı:** D günü 00:00; yalnızca D-1 23:00'a kadarki veri kullanılır. Doğrudan 24 çıktı.
  Tüm gecikmeler ≥ 24 saat.
- **Bölme:** eğitim 2016–2017 · doğrulama 2018 · test 2019 · 2020 ayrı COVID stres testi.
- **Metrikler:** MAE, RMSE, MAPE; saat, gün tipi ve tatil/normal kırılımları.

## Çalıştırma

```bash
pip install -r requirements.txt
python -m src.data                      # veri doğrulama raporu
python -m src.analysis                  # hata analizi (mevcut predictions.csv'den, saniyeler)
python -m src.models --gate             # bilgi anı sağlamlık testi (saniyeler)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_forecasting.ipynb
```

Sonuçlar Python 3.13 ve `requirements.txt`'teki sürümlerle, 2 çekirdekli CPU'da üretildi (uçtan uca 5–7 dk, GPU
gerekmez). Colab'da notebook depoyu klonlar ve yalnızca `holidays` ile `lightgbm`'i sabitler; Colab'ın TensorFlow
sürümü farklıysa GRU/LSTM metrikleri son basamaklarda farklılaşabilir.

## Sonuçlar

2019 test yılı, 8.760 saat. Derin modeller 3 tohumun ortalaması (± std). Kaynak: [`results/metrics.csv`](results/metrics.csv).

| Model | 2018 doğr. MAPE | 2019 MAE (MWh) | 2019 RMSE | 2019 MAPE | 2019 normal gün | 2019 özel gün | 2020 stres MAPE |
|---|---|---|---|---|---|---|---|
| Naive-24 (dün) | %5,73 | 1.869 | 2.878 | %5,76 | %5,51 | %8,99 | %5,92 |
| Naive-168 (geçen hafta) | %4,68 | 1.754 | 2.883 | %5,42 | %4,27 | %19,80 | %5,18 |
| Resmî plan (EPİAŞ) | %2,59 | 979 | 1.392 | %2,89 | %2,81 | %3,96 | %3,56 |
| **LightGBM** | %2,07 | **748** | **1.088** | **%2,26** | **%2,04** | %5,05 | **%2,94** |
| GRU (3 tohum) | %2,64 | 992 | 1.389 | %2,99 ± 0,28 | %2,79 | %5,54 | %4,39 |
| LSTM (3 tohum) | %2,72 | 973 | 1.287 | %2,94 ± 0,12 | %2,75 | %5,34 | %4,26 |

Özel gün = tatil, arife, köprü ve bayram ±3 gün (2019'da 27 gün).

**Bulgular** (ayrıntı: [`results/error_analysis.md`](results/error_analysis.md))

- **LightGBM resmî planı geçiyor:** 2019 MAPE %2,26'ya karşı %2,89. Fark Diebold–Mariano testinde anlamlı
  (p < 0,001). GRU ve LSTM resmî planla başa baş (p ≥ 0,5).
- **Ama üstünlük bilgi anından geliyor:** gün öncesi piyasasına teklifler D-1 12:30'da kapanıyor. Aynı LightGBM
  yalnızca D-1 11:00'a kadarki veriyle eğitilince 2019 MAPE'si %2,88 (resmî %2,89, p = 0,93); yalnızca D-2 sonuna
  kadarki veriyle %2,99. Model seçimi yapılmadı, ana sonuçlar değişmedi (`python -m src.models --gate`,
  [`results/lgbm_gate.csv`](results/lgbm_gate.csv)).
- **Saat (ufuk):** 00–05 saatlerinde GRU %1,16, LightGBM %1,85. Derin modeller D-1 23:00'ı görüyor; LightGBM'in en
  yeni gecikmesi `lag_24`. 09–15 saatlerinde sıralama tersine dönüyor: LightGBM %3,06, GRU %5,35.
- **Özel günler zayıf nokta:** bayram günlerinde LightGBM %7,42, resmî plan %3,88. Özel günlerdeki fark yalnızca
  27 günle istatistiksel olarak anlamlı değil (p = 0,34).
- **En kötü günler Kurban Bayramı 2019'da:** arifede (Cumartesi) +%13,6 fazla, bayramın 2–4. günlerinde %7–16 eksik
  tahmin. Eğitimdeki Kurban bayramları (2016, 2017) idari izinle 9–10 güne uzatılmıştı; 2019'da uzatma yoktu.
- **COVID (2020):** Nisan–Mayıs'ta tüketim 2019'a göre %15–17 düştü ve tüm modellerin MAPE'si %6–10'a çıktı.
  LightGBM Haziran'da %2,68'e dönüyor; GRU/LSTM yıl boyunca %3'ün üstünde ve fazla tahmin ediyor.
- **Geliştirme denemesi:** LightGBM'e en yeni gözlem (D-1 23:00) ve haftalık seviye farkı eklenince 2018
  doğrulama MAPE'si %2,08'den %1,86'ya iniyor (test yılına bakılmadı; `python -m src.models --ablation`).

| | |
|---|---|
| ![Saat bazında hata](results/figures/08_saat_bazli_hata.png) | ![Gün tipine göre hata](results/figures/09_gun_tipi_hata.png) |
| ![2020 COVID](results/figures/10_covid_2020.png) | ![Test haftaları](results/figures/11_test_haftalari.png) |

## Veri ve atıf

- Hedef: EPİAŞ Şeffaflık Platformu, *Gerçek Zamanlı Tüketim*, 2016–2020.
- Resmî tahmin: Kurucu, G. (2024). *Turkish electricity data*, Mendeley Data, V1,
  doi:10.17632/7z3fndwnjv.1, CC BY 4.0 (`est_demand` sütunu).
- Ayrıntılar, SHA-256 özetleri ve yapılan değişiklikler: [`data/README.md`](data/README.md).

## Lisans

Kod MIT lisanslıdır (`LICENSE`). Veri dosyaları kendi kaynaklarının koşullarına tabidir.
