# STATUS — kod tarafının tek doğruluk kaynağı

Son güncelleme: 2026-12-14 · Oturum 1/7 tamamlandı

## Oturum 1 — Repo iskeleti, veri indirme ve doğrulama ✅

**Yapılanlar**
- Repo iskeleti: README, LICENSE (MIT, kod), CLAUDE.md, .gitignore, `.claude/settings.json` (.env okuma yasağı),
  requirements.txt (geçici), `notebooks/01_forecasting.ipynb` (Bölüm 1 çalışıyor), `src/data.py`.
- Mendeley `data_final.csv` indirildi; SHA-256 Mendeley API'nin resmî özetiyle aynı.
- **Bulgu:** Mendeley'de gerçekleşen tüketim yok. `est_demand` = EPİAŞ resmî Yük Tahmin Planı
  (2015–2019'da %100'ü 100'ün katı, 4 tam gün 0, DST tekrarlı saati toplanmış). `total` = piyasa üretim programı.
- Hedef için EPİAŞ Şeffaflık Platformu "Gerçek Zamanlı Tüketim" 2016–2020 yıllık CSV'leri eklendi
  (platformda seri 31.12.2015'te başlıyor; 2015 yok).
- Doğrulama (`python -m src.data`): 43.848/43.848 saat. Yalnızca 2016-03-27 DST gününde 3 saat ham hata
  (02:00=0, 03:00 tekrarlı, 04:00 yok) → interpolasyon + `imputed=1`. Yıllık 275–292 TWh.
- Kıyas: resmî plan vs gerçekleşen MAPE: 2016 %1,56 · 2017 %2,36 · 2018 %2,59 · **2019 %2,89** · 2020 %3,56.

## Kararlar

- Hedef: EPİAŞ Gerçek Zamanlı Tüketim (MWh). Mendeley `est_demand` yalnızca resmî tahmin kıyası
  (önceki "EPİAŞ bonus kıyası" kararı böylece ek maliyetsiz çekirdek kapsama girdi).
- Dönem 2016–2020. Bölme: eğitim 2016–2017 · doğrulama 2018 · test 2019 · 2020 COVID stres testi.
  Yeniden eğitim yok. 2021 verisi indirildi ama kullanılmıyor.
- DST: 2016-03-27 tek geçiş (2015 veride yok); `dst_fixed` yerine genel `imputed` bayrağı.
- Veri dağıtımı: EPİAŞ CSV'leri (~1,2 MB) atıfla repoda (açık lisans yok; eğitim amaçlı, kaynak gösterilerek).
- Hava verisi yok; kapsam varsayılanları (Aşama 2) geçerli.
- GitHub: https://github.com/GorkemGonenc/-turkiye-saatlik-yuk-tahmini (public; GitHub Claude'a bağlı, push'u Claude yapıyor). Ad başında "-" var; yeniden adlandırılırsa README rozeti ve notebook klon satırı güncellenmeli.

## Metrikler

| Model | 2019 MAE (MWh) | 2019 MAPE |
|---|---|---|
| Resmî Yük Tahmin Planı (EPİAŞ) | — | %2,89 |

## Sonraki adım — Oturum 2: EDA ve ön işleme

- `src/features.py`: takvim (saat, gün, ay, sin/cos), `holidays.Turkey(public, half_day)`, `data/bridge_days.csv`
  (2016/2017/2018 Kurban, 2019 Ramazan köprüleri), `bayram_window` ±3, `is_ramadan`; gecikmeler 24/48/72/168/336.
- ≥3 EDA figürü (tüm seri, hafta içi/sonu günlük profil, aylık kutu, bayram yakınlaştırma) → `results/figures/`.
- Bölmeleri sabitle; 2019 tatil tarihlerini birebir kontrol et.
