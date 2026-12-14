# EDA özeti

Dönem: 2016–2018 (eğitim + doğrulama). Figürler `results/figures/0*.png`.

- Yıllık tüketim (TWh): {2016: 274.9, 2017: 290.0, 2018: 292.2, 2019: 291.1, 2020: 291.0}
- Saatlik yük (MWh, 2016–2018): min 17.796 (2016-09-13 06:00:00), ort. 32.584, maks 49.353 (2018-08-02 14:00:00)
- Normal hafta içine göre günlük enerji: Cumartesi %95,8, Pazar %85,6
- Hafta içi pik saati: kış 11:00, yaz 14:00
- Otokorelasyon: 1 sa 0,960, 24 sa 0,841, 48 sa 0,742, 72 sa 0,693, 168 sa 0,844, 336 sa 0,800
- COVID: Nisan–Mayıs 2020 tüketimi 2019'un aynı dönemine göre %-16,1

## Tatil etkisi (günlük enerji / aynı hafta gününün komşu normal günleri)

| Gün sınıfı | Gün | Ortalama | En düşük |
|---|---|---|---|
| Bayram günü | 21 | %70,2 | %64,2 |
| Köprü (idari izin, tam gün) | 4 | %88,3 | %78,5 |
| Arife (yarım gün, hafta içi) | 5 | %82,0 | %73,9 |
| Tek günlük resmî tatil (hafta içi) | 11 | %88,9 | %79,7 |
| Bayram öncesi/sonrası 3 gün (tatil değil, hafta içi) | 15 | %96,4 | %91,6 |
| Ramazan (normal hafta içi) | 57 | %100,9 | %94,2 |

## Naive-168 bayramda (Kurban 2018)

- MAPE: önceki normal hafta %3,4, bayram haftası %42,3, sonraki hafta %25,7
