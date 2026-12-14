"""Veri yükleme, doğrulama ve yerel saat ızgarasına çevirme.

İki kaynak:
- Hedef  : EPİAŞ Şeffaflık Platformu "Gerçek Zamanlı Tüketim" (MWh), yıllık CSV'ler
           data/raw/epias/gercek_zamanli_tuketim_YYYY.csv (2016-2020).
- Kıyas  : Mendeley "Turkish electricity data" `est_demand` sütunu = EPİAŞ resmî
           Yük Tahmin Planı (100 MWh'e yuvarlı). Hedef olarak KULLANILMAZ.

Kullanım (repo kökünden):
    python -m src.data
Çıktı: ekrana Markdown doğrulama raporu + results/data_validation.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EPIAS_DIR = ROOT / "data/raw/epias"
MENDELEY_CSV = ROOT / "data/raw/data_final.csv"
MENDELEY_SHA256 = "6547764b76561faccd9a6297344d5fbfe4807cbfe1565adc0eee1c34babf3c7d"

START = pd.Timestamp("2016-01-01 00:00")  # EPİAŞ gerçek zamanlı tüketim 31.12.2015'te başlıyor
END = pd.Timestamp("2020-12-31 23:00")
EXPECTED_ROWS = 43_848  # 1827 gün x 24 saat
DST_DAY = "2016-03-27"  # Türkiye'nin son yaz saati geçişi (sonra sabit UTC+3)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def full_index() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="h", name="timestamp")


# ---------------------------------------------------------------- ham okuma
def read_epias_raw(folder: str | Path = EPIAS_DIR) -> pd.DataFrame:
    """Yıllık EPİAŞ CSV'lerini birleştir (satır silmez). Biçim: 'Tarih;Saat;Tüketim Miktarı(MWh)',
    gün.ay.yıl, binlik '.', ondalık ','; dosyalarda çift BOM ve CRLF var."""
    parts = []
    for f in sorted(Path(folder).glob("gercek_zamanli_tuketim_*.csv")):
        d = pd.read_csv(f, sep=";", decimal=",", thousands=".", encoding="utf-8-sig", dtype={0: str, 1: str})
        d.columns = ["tarih", "saat", "load"]
        d["tarih"] = d["tarih"].str.replace("﻿", "", regex=False)
        d.insert(0, "timestamp", pd.to_datetime(d["tarih"] + " " + d["saat"], format="%d.%m.%Y %H:%M"))
        d["source_file"] = f.name
        parts.append(d[["timestamp", "load", "source_file"]])
    if not parts:
        raise FileNotFoundError(f"{folder} içinde gercek_zamanli_tuketim_*.csv yok")
    return pd.concat(parts, ignore_index=True)


def read_mendeley_raw(path: str | Path = MENDELEY_CSV) -> pd.DataFrame:
    d = pd.read_csv(path, index_col=0)
    d.insert(0, "timestamp", pd.to_datetime(d["Datetime"]))
    return d


# ---------------------------------------------------------------- temizleme
def to_regular_grid(raw: pd.DataFrame, col: str, interpolate: bool = True) -> pd.DataFrame:
    """Yerel saatte düzenli ızgara. ≤0 değerler eksik sayılır; tekrarlı saatler ortalanır;
    eksikler (interpolate=True ise) zamana göre doğrusal doldurulur ve `imputed=1` ile işaretlenir.
    Hiçbir gerçek gözlem silinmez veya değiştirilmez (bayram düşüşleri dahil)."""
    s = raw[["timestamp", col]].copy()
    s.loc[s[col] <= 0, col] = np.nan
    g = s.groupby("timestamp")[col]
    out = g.mean().reindex(full_index()).to_frame(col)
    dup = (g.size() > 1).reindex(out.index, fill_value=False)
    missing = out[col].isna()
    if interpolate:
        out[col] = out[col].interpolate("time", limit_direction="both")
    out["imputed"] = (missing | dup).astype(np.int8)
    return out


def load_target() -> pd.DataFrame:
    """Model hedefi: düzenli 43.848 saatlik gerçek tüketim (MWh), `load` + `imputed`."""
    return to_regular_grid(read_epias_raw(), "load")


def load_official_forecast() -> pd.Series:
    """EPİAŞ resmî Yük Tahmin Planı (kıyas). Eksik/0 saatler NaN kalır (kıyas serisi doldurulmaz)."""
    m = read_mendeley_raw()
    return to_regular_grid(m, "est_demand", interpolate=False)["est_demand"].rename("official_fc")


# ---------------------------------------------------------------- doğrulama
def validate_raw(raw: pd.DataFrame, col: str) -> dict:
    ts = raw["timestamp"]
    full = full_index()
    in_rng = raw[(ts >= START) & (ts <= END)]
    t = in_rng["timestamp"]
    y = in_rng[col]
    return {
        "n_rows_in_range": int(len(in_rng)),
        "n_rows_out_of_range": int(len(raw) - len(in_rng)),
        "expected_rows": EXPECTED_ROWS,
        "first": str(t.min()), "last": str(t.max()),
        "is_sorted": bool(t.is_monotonic_increasing),
        "duplicate_hours": sorted({str(x) for x in t[t.duplicated(keep=False)]}),
        "missing_hours": [str(x) for x in full.difference(pd.DatetimeIndex(t.unique()))],
        "nonpositive_hours": [str(x) for x in t[y <= 0]],
        "nulls": int(y.isna().sum()),
        "stats": {k: round(float(v), 2) for k, v in y[y > 0].describe().items()},
        "dst_day_rows": {str(a): float(b) for a, b in
                         in_rng.loc[t.dt.strftime("%Y-%m-%d") == DST_DAY, ["timestamp", col]].values},
    }


def _summ(lst, k=6):
    return f"{len(lst)}" + (f" ({', '.join(lst[:k])}{' …' if len(lst) > k else ''})" if lst else "")


def build_report() -> tuple[dict, str]:
    ep_raw = read_epias_raw()
    me_raw = read_mendeley_raw()
    target = to_regular_grid(ep_raw, "load")
    fc = load_official_forecast()
    v_ep = validate_raw(ep_raw, "load")
    v_me = validate_raw(me_raw, "est_demand")
    both = pd.concat([target["load"], fc], axis=1).dropna()
    err = both["official_fc"] - both["load"]
    bench = {
        "hours": int(len(both)),
        "mae": round(float(err.abs().mean()), 1),
        "mape_pct": round(float((err.abs() / both["load"]).mean() * 100), 2),
        "bias_mwh": round(float(err.mean()), 1),
        "mape_by_year": (err.abs() / both["load"] * 100).groupby(both.index.year).mean().round(2).to_dict(),
        "rounded_to_100_share_by_year": (fc.dropna() % 100 == 0).groupby(fc.dropna().index.year).mean().round(3).to_dict(),
    }
    files = {f.name: sha256(f) for f in sorted(EPIAS_DIR.glob("*.csv"))}
    files[MENDELEY_CSV.name] = sha256(MENDELEY_CSV)
    rep = {
        "files_sha256": files,
        "mendeley_sha256_matches_official": files[MENDELEY_CSV.name] == MENDELEY_SHA256,
        "target_raw": v_ep, "official_fc_raw": v_me,
        "target_clean": {"rows": int(len(target)), "imputed_hours": target.index[target["imputed"] == 1].astype(str).tolist(),
                         "all_finite": bool(np.isfinite(target["load"]).all())},
        "official_fc_missing_hours_after_grid": int(fc.isna().sum()),
        "official_fc_vs_actual": bench,
        "annual_twh_actual": (target["load"].groupby(target.index.year).sum() / 1e6).round(1).to_dict(),
    }
    md = [
        "# Veri doğrulama raporu", "",
        f"Dönem: {START:%Y-%m-%d} – {END:%Y-%m-%d}, beklenen {EXPECTED_ROWS} saat (yerel saat, Europe/Istanbul).", "",
        "## Hedef — EPİAŞ Gerçek Zamanlı Tüketim (MWh)", "",
        f"- Satır: {v_ep['n_rows_in_range']} (aralık dışı {v_ep['n_rows_out_of_range']}); sıralı: {v_ep['is_sorted']}; boş: {v_ep['nulls']}",
        f"- Tekrarlı saat: {_summ(v_ep['duplicate_hours'])}; eksik saat: {_summ(v_ep['missing_hours'])}; ≤0 değer: {_summ(v_ep['nonpositive_hours'])}",
        f"- {DST_DAY} ham satırları: {v_ep['dst_day_rows']}",
        f"- İstatistik (MWh): min {v_ep['stats']['min']}, ort. {v_ep['stats']['mean']}, maks {v_ep['stats']['max']}",
        f"- Temiz seri: {rep['target_clean']['rows']} satır, doldurulan saat {_summ(rep['target_clean']['imputed_hours'])}",
        f"- Yıllık tüketim (TWh): {rep['annual_twh_actual']}", "",
        "## Kıyas — Mendeley `est_demand` = EPİAŞ resmî Yük Tahmin Planı", "",
        f"- SHA-256 Mendeley resmî özetiyle aynı: {rep['mendeley_sha256_matches_official']}",
        f"- 100'e yuvarlı oranı (yıllara göre): {bench['rounded_to_100_share_by_year']}",
        f"- Eksik saat: {_summ(v_me['missing_hours'])}; ≤0 saat: {len(v_me['nonpositive_hours'])} "
        f"(tam günler: {sorted({h[:10] for h in v_me['nonpositive_hours']})})",
        f"- Resmî plan vs gerçekleşen ({bench['hours']} saat): MAE {bench['mae']} MWh, MAPE %{bench['mape_pct']}, "
        f"sapma {bench['bias_mwh']} MWh; yıllık MAPE {bench['mape_by_year']}", "",
        "## Dosya özetleri (SHA-256)", "",
    ] + [f"- `{k}`: `{v}`" for k, v in files.items()]
    return rep, "\n".join(md)


def main() -> None:
    rep, md = build_report()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "data_validation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "data_validation.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
