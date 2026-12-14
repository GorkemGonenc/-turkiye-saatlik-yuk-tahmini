# Türkiye saatlik elektrik tüketiminin gün öncesi tahmini

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GorkemGonenc/-turkiye-saatlik-yuk-tahmini/blob/main/notebooks/01_forecasting.ipynb)

Türkiye'nin ulusal saatlik elektrik tüketimini (MWh) bir gün önceden, 24 saat için tahmin eden bir
makine/derin öğrenme projesi. Modeller sırasıyla naive-24 ve naive-168 taban çizgileri, LightGBM,
GRU (ana derin model) ve LSTM. Sonuçlar EPİAŞ'ın **resmî Yük Tahmin Planı** ile de karşılaştırılıyor.

## Kurgu

- **Tahmin anı:** D günü 00:00; yalnızca D-1 23:00'a kadarki veri kullanılır. Doğrudan 24 çıktı.
  Tüm gecikmeler ≥ 24 saat.
- **Bölme:** eğitim 2016–2017 · doğrulama 2018 · test 2019 · 2020 ayrı COVID stres testi.
- **Metrikler:** MAE, RMSE, MAPE; saat, gün tipi ve tatil/normal kırılımları.

## Çalıştırma

```bash
pip install -r requirements.txt
python -m src.data                      # veri doğrulama raporu
jupyter nbconvert --to notebook --execute --inplace notebooks/01_forecasting.ipynb
```

## Sonuçlar

_Oturum 5'te doldurulacak._ Kıyas çıtası: resmî Yük Tahmin Planı'nın 2019 MAPE'si **%2,89**.

## Veri ve atıf

- Hedef: EPİAŞ Şeffaflık Platformu, *Gerçek Zamanlı Tüketim*, 2016–2020.
- Resmî tahmin: Kurucu, G. (2024). *Turkish electricity data*, Mendeley Data, V1,
  doi:10.17632/7z3fndwnjv.1, CC BY 4.0 (`est_demand` sütunu).
- Ayrıntılar, SHA-256 özetleri ve yapılan değişiklikler: [`data/README.md`](data/README.md).

## Lisans

Kod MIT lisanslıdır (`LICENSE`). Veri dosyaları kendi kaynaklarının koşullarına tabidir.
