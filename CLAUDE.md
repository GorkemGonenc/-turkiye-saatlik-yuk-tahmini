# CLAUDE.md — Türkiye saatlik yük tahmini

Ders projesi: Türkiye ulusal saatlik elektrik talebinin gün öncesi (24 sa) tahmini.
Naive-24/168 → LightGBM → GRU (ana) + LSTM. Teslim: 3–5 sayfalık rapor + bu repo/Colab linki.

## Durum ve senkronizasyon
- Kod tarafının tek doğruluk kaynağı: `STATUS.md`. Oturum başında oku.
- Kararlar/rapor claude.ai projesinde: `claude/ML proje durumu.md`. Oturum başında `project_read` ile oku,
  yeni kararları `STATUS.md` > Kararlar'a işle.
- Her oturumun kapanışı: `STATUS.md` güncelle → commit + push → aynı içeriği `claude/ML proje durumu.md`'ye
  yansıt → proje belleğini güncelle.

## Doğrulama komutları
- Veri: `python -m src.data` (→ `results/data_validation.md`)
- Özellikler/EDA: `python -m src.eda` (→ `results/figures/01–05`, `results/eda_summary.md`);
  sızıntı: `python -c "from src import features; assert features.leakage_test()"`
- Naive + LightGBM: `python -m src.models` (→ `results/predictions.csv`, `results/metrics.csv`, figür 06)
- GRU/LSTM: `python -m src.deep` (→ aynı iki dosyaya kendi sütunları, figür 07; ~4 dk);
  yapılandırma ablasyonu `python -m src.deep --ablation` (~20 dk, yalnızca 2018 doğrulama)
- Hata analizi: `python -m src.analysis` (yalnızca `predictions.csv`'den → figür 08–11, `results/error_*.csv`,
  `worst_days.csv`, `dm_tests.csv`, `error_analysis.md`; ~4 sn); LightGBM en yeni gözlem denemesi
  `python -m src.models --ablation` (yalnızca 2018 doğrulama → `results/lgbm_ablation.csv`);
  bilgi anı sağlamlık testi `python -m src.models --gate` (GÖP 12:30 / D-2 kurguları → `results/lgbm_gate.csv`, ~6 sn)
- Uçtan uca: `jupyter nbconvert --to notebook --execute --inplace notebooks/01_forecasting.ipynb`
  (Colab CPU'da < 30 dk hedefi; 2 çekirdek bulut CPU'da 5–7 dk)

## Kesin kurallar
- **Sızıntı:** tahmin D günü 00:00'da, D-1 23:00'a kadarki veriyle. Tüm gecikmeler ≥ 24 sa
  (24, 48, 72, 168, 336); kayan istatistikler `y.shift(24).rolling(...)`. Ölçekleyici yalnızca eğitimde fit.
- **Bölme:** eğitim 2016–2017, doğrulama 2018, test 2019, 2020 ayrı COVID stres testi. Yeniden eğitim yok.
- **Veri silme yok:** bayram/tatil düşüşleri aykırı değer değildir. Ham CSV'ye dokunma.
- **Hedef:** EPİAŞ Gerçek Zamanlı Tüketim (`src.data.load_target`, 43.848 saat, 2016–2020).
  Mendeley `est_demand` = resmî Yük Tahmin Planı → yalnızca kıyas (`load_official_forecast`), asla hedef/özellik değil.
- DST/ham hata: `to_regular_grid` (≤0 → eksik, tekrar → ortalama, eksik → interpolasyon, `imputed` bayrağı).
- Hava verisi çekirdek modellerde yok. Sır/kimlik bilgisi repoya girmez (`.env` okunmaz).
- Figürler `results/figures/*.png`, 300 dpi, 6,5 inç genişlik; notebook'a gömülmez. Model renkleri sabit.
- Tohum 42; Keras: `keras.utils.set_random_seed(42)`, `recurrent_dropout` yok.

## Düzen
`src/data.py` (yükleme/doğrulama) · `src/features.py` (özellikler, `SPLITS`, `xy`) · `src/eda.py` ·
`src/viz.py` (stil + sabit `MODEL_COLORS`; yeni figürler bunu kullanır) · `src/models.py` (naive, LightGBM) ·
`src/deep.py` (GRU/LSTM, TensorFlow) · `src/evaluate.py` (`predictions.csv` birleştirme, `metrics.csv`) ·
`src/figures.py` (model figürleri) · `src/analysis.py` (hata analizi; yeniden eğitim yok)
Köprü günleri `data/bridge_days.csv` (kaynaklı; yalnızca ilan edilmiş idari izinler).
`notebooks/01_forecasting.ipynb` mantığı `src/`'den çağırır. Sonuçlar `results/`.
