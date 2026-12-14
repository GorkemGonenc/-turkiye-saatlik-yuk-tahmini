"""Özellik mühendisliği ve sabit veri bölmeleri.

Tahmin kurgusu: D günü 00:00'da, D-1 23:00'a kadarki gerçekleşmelerle D gününün 24 saati.
Bu yüzden hedefe bağlı her özellik en az 24 saat gecikmelidir (LAGS, kayan istatistikler
`y.shift(24).rolling(...)`). Takvim/tatil özellikleri önceden bilinir; sızıntı değildir.

Kullanım:
    from src import features
    df = features.build_feature_table()          # 43.848 satır: hedef + özellikler + split
    X, y = features.xy(df, "train")              # ısınma satırları (ilk 14 gün) hariç
    features.leakage_test()                      # True dönmeli
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from src import data

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_CSV = ROOT / "data/bridge_days.csv"
YEARS = range(2016, 2021)

LAGS = (24, 48, 72, 168, 336)
ROLLS = (24, 168)
HALF_DAY_FROM = 13  # arife ve 28 Ekim: saat 13.00'ten itibaren tatil
BAYRAM_WINDOW = 3   # bayram dönemi öncesi/sonrası ± gün
WARMUP_HOURS = max(LAGS)  # en uzun gecikme; ilk 14 gün modele girmez

# Diyanet takvimi; Ümmülkurâ (hijridate) ile çapraz kontrol edildi. Bitiş = bayramın 1. gününden önceki gün.
RAMADAN_START = {2016: "2016-06-06", 2017: "2017-05-27", 2018: "2018-05-16", 2019: "2019-05-06", 2020: "2020-04-24"}

SPLITS = {
    "train": ("2016-01-01", "2017-12-31"),
    "val": ("2018-01-01", "2018-12-31"),
    "test": ("2019-01-01", "2019-12-31"),
    "stress": ("2020-01-01", "2020-12-31"),  # COVID; ayrı raporlanır
}

CALENDAR_COLS = [
    "hour", "dow", "month", "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_public_holiday", "is_half_day", "is_bridge", "is_offday", "is_bayram",
    "bayram_window", "bayram_pre", "bayram_post", "is_ramadan",
    "offday_lag24", "offday_lag168",
]
LAG_COLS = [f"lag_{k}" for k in LAGS] + [f"roll_{s}_{w}" for w in ROLLS for s in ("mean", "std")]
FEATURE_COLS = CALENDAR_COLS + LAG_COLS


# ---------------------------------------------------------------- takvim
@lru_cache(maxsize=1)
def holiday_sets() -> dict[str, frozenset | tuple]:
    pub = holidays.Turkey(years=YEARS, categories=("public",))
    half = holidays.Turkey(years=YEARS, categories=("half_day",))
    bayram = {pd.Timestamp(d) for d, n in pub.items() if "Ramazan" in n or "Kurban" in n}
    days = sorted(bayram)
    periods, start = [], days[0]  # ardışık bayram günlerini dönemlere grupla
    for prev, cur in zip(days, days[1:] + [None]):
        if cur is None or cur - prev > pd.Timedelta(days=1):
            name = pub.get(start.date())
            periods.append((start, prev, name))
            start = cur
    return {
        "public": frozenset(pd.Timestamp(d) for d in pub),
        "half_day": frozenset(pd.Timestamp(d) for d in half),
        "bayram": frozenset(bayram),
        "periods": tuple(periods),  # (ilk gün, son gün, ad)
    }


def load_bridge_days(path: str | Path = BRIDGE_CSV) -> pd.DataFrame:
    b = pd.read_csv(path, parse_dates=["date"])
    assert set(b["scope"]) <= {"full", "morning"}, "scope yalnızca full/morning olabilir"
    return b


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Önceden bilinen saatlik takvim ve tatil özellikleri (hedefe bağlı değil)."""
    hs = holiday_sets()
    day = index.normalize()
    hour = index.hour.to_numpy()
    f = pd.DataFrame(index=index)
    f["hour"] = hour
    f["dow"] = index.dayofweek
    f["month"] = index.month
    f["is_weekend"] = (f["dow"] >= 5).astype(np.int8)
    for name, val, period in (("hour", hour, 24), ("dow", f["dow"], 7), ("doy", index.dayofyear - 1, 365.25)):
        ang = 2 * np.pi * np.asarray(val) / period
        f[f"{name}_sin"], f[f"{name}_cos"] = np.sin(ang), np.cos(ang)

    f["is_public_holiday"] = day.isin(hs["public"]).astype(np.int8)
    f["is_half_day"] = (day.isin(hs["half_day"]) & (hour >= HALF_DAY_FROM)).astype(np.int8)
    b = load_bridge_days()
    full = day.isin(b.loc[b["scope"] == "full", "date"])
    morning = day.isin(b.loc[b["scope"] == "morning", "date"]) & (hour < HALF_DAY_FROM)
    f["is_bridge"] = (full | morning).astype(np.int8)
    f["is_offday"] = f[["is_public_holiday", "is_half_day", "is_bridge"]].max(axis=1).astype(np.int8)
    f["is_bayram"] = day.isin(hs["bayram"]).astype(np.int8)

    pre = np.zeros(len(index), bool)
    post = np.zeros(len(index), bool)
    w = pd.Timedelta(days=BAYRAM_WINDOW)
    for first, last, _ in hs["periods"]:
        pre |= (day >= first - w) & (day < first)
        post |= (day > last) & (day <= last + w)
    f["bayram_pre"], f["bayram_post"] = pre.astype(np.int8), post.astype(np.int8)
    f["bayram_window"] = (pre | post | f["is_bayram"].astype(bool)).astype(np.int8)

    ram = np.zeros(len(index), bool)
    for y, s in RAMADAN_START.items():
        first_ramazan = min(p[0] for p in hs["periods"] if p[0].year == y and "Ramazan" in p[2])
        ram |= (day >= pd.Timestamp(s)) & (day < first_ramazan)
    f["is_ramadan"] = ram.astype(np.int8)

    # Gecikme özelliklerinin ait olduğu saatin tatil durumu (ör. dün bayramsa lag_24 düşüktür)
    off_full = calendar_offday(index - pd.Timedelta(hours=24)), calendar_offday(index - pd.Timedelta(hours=168))
    f["offday_lag24"], f["offday_lag168"] = off_full
    return f


def calendar_offday(index: pd.DatetimeIndex) -> np.ndarray:
    """Herhangi bir saat için resmî/yarım gün/idari izin bayrağı (dönem dışı tarihler de olabilir)."""
    hs = holiday_sets()
    day = index.normalize()
    hour = index.hour
    b = load_bridge_days()
    off = (day.isin(hs["public"])
           | (day.isin(hs["half_day"]) & (hour >= HALF_DAY_FROM))
           | day.isin(b.loc[b["scope"] == "full", "date"])
           | (day.isin(b.loc[b["scope"] == "morning", "date"]) & (hour < HALF_DAY_FROM)))
    return np.asarray(off, dtype=np.int8)


# ---------------------------------------------------------------- gecikmeler
def lag_features(y: pd.Series) -> pd.DataFrame:
    """Hedefe bağlı özellikler; hepsi ≥24 saat geride (sızıntı kuralı)."""
    f = pd.DataFrame(index=y.index)
    for k in LAGS:
        assert k >= 24
        f[f"lag_{k}"] = y.shift(k)
    base = y.shift(24)
    for w in ROLLS:
        f[f"roll_mean_{w}"] = base.rolling(w).mean()
        f[f"roll_std_{w}"] = base.rolling(w).std()
    return f


# ---------------------------------------------------------------- tablo ve bölmeler
def assign_split(index: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(pd.NA, index=index, dtype="string", name="split")
    for name, (a, b) in SPLITS.items():
        s[(index >= pd.Timestamp(a)) & (index < pd.Timestamp(b) + pd.Timedelta(days=1))] = name
    return s


def build_feature_table(target: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hedef (`load`), veri kalitesi bayrağı (`imputed`), tüm özellikler, `split`, `warmup`."""
    t = data.load_target() if target is None else target
    df = pd.concat([t[["load", "imputed"]], calendar_features(t.index), lag_features(t["load"])], axis=1)
    df["split"] = assign_split(df.index)
    df["warmup"] = df[LAG_COLS].isna().any(axis=1).astype(np.int8)
    assert df["split"].notna().all()
    assert df["warmup"].sum() == WARMUP_HOURS and df.loc[df["warmup"] == 1, "split"].eq("train").all()
    return df


def xy(df: pd.DataFrame, split: str, cols: list[str] = FEATURE_COLS) -> tuple[pd.DataFrame, pd.Series]:
    m = (df["split"] == split) & (df["warmup"] == 0)
    return df.loc[m, cols], df.loc[m, "load"]


# ---------------------------------------------------------------- denetimler
def leakage_test(n_trials: int = 20, seed: int = 42) -> bool:
    """Rastgele t0 saatindeki hedefi boz → hiçbir özellik t0+24 sa'ten önce değişmemeli.
    Ayrıca: D gününün herhangi bir saatini besleyen en yeni hedef değeri ≤ D-1 23:00 olmalı."""
    y = data.load_target()["load"]
    base = lag_features(y)
    rng = np.random.default_rng(seed)
    for t0 in rng.choice(y.index[WARMUP_HOURS:-WARMUP_HOURS], n_trials, replace=False):
        y2 = y.copy()
        y2[t0] *= 3.0
        diff = ~np.isclose(lag_features(y2).fillna(-1).to_numpy(), base.fillna(-1).to_numpy())
        changed = base.index[diff.any(axis=1)]
        assert changed.min() >= t0 + pd.Timedelta(hours=24), f"sızıntı: {t0} → {changed.min()}"
        # gün öncesi kurgu: değişen ilk saat, t0'ın ait olduğu günden sonraki bir günde olmalı
        assert changed.min().normalize() > pd.Timestamp(t0).normalize()
    return True


def check_2019_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """Test yılı tatil bayraklarının günlük özeti (araştırma raporundaki tabloyla birebir karşılaştırma için)."""
    d = df.loc["2019", ["is_public_holiday", "is_half_day", "is_bridge", "is_bayram"]]
    g = d.groupby(d.index.normalize()).sum()
    return g[(g > 0).any(axis=1)]
