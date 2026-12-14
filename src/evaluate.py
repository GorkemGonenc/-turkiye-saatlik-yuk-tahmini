"""Tahminlerin tek dosyada toplanması ve metrikler.

`results/predictions.csv`: doğrulama (2018), test (2019) ve stres (2020) saatleri; gerçekleşen,
resmî plan, gün tipi ve her modelin tahmini. Derin modeller tohum başına ayrı sütundur
(`gru_s42`, `gru_s43`, ...). Her oturum yalnızca kendi sütunlarını ekler/yeniler.

`results/metrics.csv`: bölme × alt küme × model için MAE, RMSE, MAPE ve sapma (bias).
- Resmî planın eksik saatleri (NaN) TÜM modellerde aynı maskeyle dışarıda kalır (adil kıyas).
- Alt kümeler: `all`, `normal` (tatil/arife/köprü ve bayram ±3 gün penceresi dışı günler),
  `special` (geri kalan günler).
- Çok tohumlu modellerde metrikler tohum başına hesaplanır; ortalama ve standart sapma verilir.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import data

ROOT = Path(__file__).resolve().parents[1]
PRED_FILE = ROOT / "results/predictions.csv"
METRICS_FILE = ROOT / "results/metrics.csv"

EVAL_SPLITS = ("val", "test", "stress")
SUBSETS = ("all", "normal", "special")
BASE_COLS = ["split", "actual", "official", "normal_day"]
MODEL_ORDER = ["naive24", "naive168", "official", "lgbm", "gru", "lstm"]
SPLIT_LABELS = {"val": "2018 doğrulama", "test": "2019 test", "stress": "2020 stres"}
LEAKAGE_ALARM_MAPE = 1.0  # gün öncesi kurguda normal günlerde %1 altı → önce sızıntı şüphesi


def normal_day(df: pd.DataFrame) -> pd.Series:
    """Saat bazında: ait olduğu gün tatil/arife/köprü içermiyor ve bayram ±3 gün penceresinde değil."""
    day = df.index.normalize()
    special = (df["is_offday"].groupby(day).transform("max") | df["bayram_window"].groupby(day).transform("max"))
    return (special == 0).astype(np.int8).rename("normal_day")


def base_frame(df: pd.DataFrame) -> pd.DataFrame:
    m = df["split"].isin(EVAL_SPLITS)
    idx = df.index[m]
    return pd.DataFrame({
        "split": df.loc[m, "split"].astype(str),
        "actual": df.loc[m, "load"],
        "official": data.load_official_forecast().reindex(idx),
        "normal_day": normal_day(df).loc[m],
    }, index=idx)


def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PRED_FILE, index_col="timestamp", parse_dates=["timestamp"])


def update_predictions(df: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Temel sütunları yeniden kurar; dosyadaki diğer modellerin sütunlarını korur, `preds`
    sütunlarını ekler/yeniler. Satırlar yalnızca değerlendirme bölmeleridir."""
    out = base_frame(df)
    if PRED_FILE.exists():
        old = load_predictions()
        keep = [c for c in old.columns if c not in BASE_COLS and c not in preds.columns]
        out = out.join(old[keep])
    out = out.join(preds.reindex(out.index))
    out.index.name = "timestamp"
    PRED_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PRED_FILE, float_format="%.1f")
    return out


# ---------------------------------------------------------------- metrikler
def scores(y: np.ndarray, yhat: np.ndarray) -> dict:
    e = yhat - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mape": float(100 * np.mean(np.abs(e) / y)), "bias": float(np.mean(e))}


def model_groups(cols) -> dict[str, list[str]]:
    """`gru_s42`, `gru_s43` → {'gru': [...]}; tek sütunlu modeller kendi adıyla."""
    g: dict[str, list[str]] = {}
    for c in cols:
        g.setdefault(re.sub(r"_s\d+$", "", c), []).append(c)
    return g


def evaluate(pred: pd.DataFrame) -> pd.DataFrame:
    mcols = ["official"] + [c for c in pred.columns if c not in BASE_COLS]
    groups = model_groups(mcols)
    valid = pred["official"].notna() & pred[mcols].notna().all(axis=1)
    rows = []
    for split in EVAL_SPLITS:
        for subset in SUBSETS:
            m = valid & (pred["split"] == split)
            if subset != "all":
                m &= pred["normal_day"] == (1 if subset == "normal" else 0)
            y = pred.loc[m, "actual"].to_numpy()
            for name, cols in groups.items():
                per_seed = pd.DataFrame([scores(y, pred.loc[m, c].to_numpy()) for c in cols])
                row = {"split": split, "subset": subset, "model": name, "n_hours": int(m.sum()),
                       "n_seeds": len(cols), **per_seed.mean().to_dict()}
                sd = per_seed.std(ddof=1) if len(cols) > 1 else per_seed.iloc[0] * np.nan
                row.update({f"{k}_std": v for k, v in sd.to_dict().items() if k != "bias"})
                rows.append(row)
    out = pd.DataFrame(rows)
    rank = {"split": list(EVAL_SPLITS), "subset": list(SUBSETS), "model": MODEL_ORDER}
    keys = {k: out[k].map({v: i for i, v in enumerate(vals)}).fillna(len(vals)) for k, vals in rank.items()}
    order = np.lexsort([keys["model"], keys["subset"], keys["split"]])
    return out.iloc[order].reset_index(drop=True)


def save_metrics(m: pd.DataFrame) -> pd.DataFrame:
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    m.round({"mae": 1, "rmse": 1, "mape": 3, "bias": 1, "mae_std": 1, "rmse_std": 1, "mape_std": 3}) \
        .to_csv(METRICS_FILE, index=False)
    return m


def leakage_alarm(m: pd.DataFrame) -> list[str]:
    """Öğrenen modellerden 2019 normal günlerde MAPE < %1 olanlar (boş liste = alarm yok)."""
    s = m[(m["split"] == "test") & (m["subset"] == "normal") & ~m["model"].isin(["naive24", "naive168", "official"])]
    return s.loc[s["mape"] < LEAKAGE_ALARM_MAPE, "model"].tolist()


# ---------------------------------------------------------------- tablo
def _pct(x: float, sd: float = np.nan) -> str:
    s = f"%{x:.2f}".replace(".", ",")
    return s + (f" ± {sd:.2f}".replace(".", ",") if np.isfinite(sd) else "")


def _mwh(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def markdown_table(m: pd.DataFrame) -> str:
    """Özet: 2019 test MAE/RMSE/MAPE + normal/özel gün MAPE + 2018 ve 2020 MAPE."""
    from src.viz import MODEL_LABELS

    def get(split, subset, model):
        r = m[(m["split"] == split) & (m["subset"] == subset) & (m["model"] == model)]
        return r.iloc[0] if len(r) else None

    head = ("| Model | 2018 doğr. MAPE | 2019 MAE (MWh) | 2019 RMSE | 2019 MAPE | 2019 normal gün | "
            "2019 özel gün | 2020 stres MAPE |")
    lines = [head, "|" + "---|" * 8]
    for model in [x for x in MODEL_ORDER if x in set(m["model"])]:
        t = get("test", "all", model)
        cells = [MODEL_LABELS.get(model, model) + (f" ({int(t['n_seeds'])} tohum)" if t["n_seeds"] > 1 else ""),
                 _pct(get("val", "all", model)["mape"]),
                 _mwh(t["mae"]), _mwh(t["rmse"]), _pct(t["mape"], t["mape_std"]),
                 _pct(get("test", "normal", model)["mape"]), _pct(get("test", "special", model)["mape"]),
                 _pct(get("stress", "all", model)["mape"])]
        lines.append("| " + " | ".join(cells) + " |")
    n = get("test", "all", "official")
    lines.append(f"\nKıyas saatleri: 2019'da {int(n['n_hours'])} saat (resmî planın eksik saatleri tüm modellerde "
                 "dışarıda). Özel gün = tatil, arife, köprü ve bayram ±3 gün.")
    return "\n".join(lines)
