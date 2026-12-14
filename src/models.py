"""Taban çizgileri ve LightGBM (Oturum 3).

- naive-24  : dünün aynı saati      (= `lag_24`)
- naive-168 : geçen haftanın aynı saati (= `lag_168`)
- LightGBM  : tek global model; her satır bir hedef saat, özellikler `features.FEATURE_COLS`
              (takvim + ≥24 sa gecikmeler). Hedef saatin `hour` özelliği ufku da belirlediği
              için tek model 24 çıktıyı doğrudan üretir. Erken durdurma 2018 doğrulama yılında.

Kullanım (repo kökünden):  python -m src.models
Çıktı: results/predictions.csv, results/metrics.csv, results/figures/06_ozellik_onemi.png

Geliştirme denemesi (Oturum 5, `python -m src.models --ablation`, birkaç saniye): Oturum 5 hata analizinde
derin modellerin ilk saatlerde LightGBM'den belirgin iyi olduğu görüldü (D-1 23:00'ı görüyorlar; LightGBM'in en
yeni gecikmesi `lag_24`). Hipotez, en yeni gözlemi (`LAST_OBS_COLS`) ekleyerek YALNIZCA 2018 doğrulama yılında
sınanır; ana model değişmez, test yılı bu karşılaştırmada kullanılmaz. Çıktı: results/lgbm_ablation.csv
"""
from __future__ import annotations

import inspect
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import features as F

ROOT = Path(__file__).resolve().parents[1]
ABLATION_FILE = ROOT / "results/lgbm_ablation.csv"
LAST_OBS_COLS = ["last_obs", "last_obs_wow"]
SEED = 42
LGBM_PARAMS = dict(
    objective="l1",            # MAE; bayram diplerine karşı L2'den dayanıklı
    learning_rate=0.05,
    num_leaves=31,
    n_estimators=2000,         # üst sınır; erken durdurma belirler
    random_state=SEED,
    deterministic=True,        # aynı girdi + parametre → aynı model
    force_row_wise=True,       # deterministic için önerilen eşlik ayarı
    verbose=-1,
)
EARLY_STOPPING_ROUNDS = 100


def naive_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Naive tahminler doğrudan gecikme sütunlarıdır (ısınma saatlerinde NaN)."""
    return pd.DataFrame({"naive24": df["lag_24"], "naive168": df["lag_168"]}, index=df.index)


def fit_lgbm(df: pd.DataFrame, params: dict | None = None, cols: list[str] = F.FEATURE_COLS) -> lgb.LGBMRegressor:
    X_tr, y_tr = F.xy(df, "train", cols)
    X_va, y_va = F.xy(df, "val", cols)
    model = lgb.LGBMRegressor(**(params or LGBM_PARAMS))
    # LightGBM ≥4.7 `eval_X/eval_y` ister, eski sürümler (ör. Colab) `eval_set`; ikisi de aynı işi yapar
    ev = ({"eval_X": (X_va,), "eval_y": (y_va,)} if "eval_X" in inspect.signature(model.fit).parameters
          else {"eval_set": [(X_va, y_va)]})
    model.fit(X_tr, y_tr, eval_metric="l1", **ev,
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    return model


def lgbm_predictions(model: lgb.LGBMRegressor, df: pd.DataFrame) -> pd.Series:
    m = df["warmup"] == 0
    p = pd.Series(np.nan, index=df.index, name="lgbm")
    p[m] = model.predict(df.loc[m, F.FEATURE_COLS], num_iteration=model.best_iteration_)
    return p


def feature_importance(model: lgb.LGBMRegressor) -> pd.Series:
    """Kazanç (gain) tabanlı önem, toplam = %100."""
    gain = model.booster_.feature_importance(importance_type="gain", iteration=model.best_iteration_)
    s = pd.Series(gain, index=F.FEATURE_COLS, name="gain_pct")
    return (100 * s / s.sum()).sort_values(ascending=False)


def check_determinism(df: pd.DataFrame, model: lgb.LGBMRegressor) -> bool:
    """Aynı ayarlarla ikinci eğitim birebir aynı tahmini vermeli."""
    m2 = fit_lgbm(df)
    X, _ = F.xy(df, "test")
    a = model.predict(X, num_iteration=model.best_iteration_)
    b = m2.predict(X, num_iteration=m2.best_iteration_)
    return model.best_iteration_ == m2.best_iteration_ and bool(np.array_equal(a, b))


def run(df: pd.DataFrame | None = None) -> dict:
    """Oturum 3 hattı: naive + LightGBM → tahmin/metrik dosyaları ve özellik önem figürü."""
    from src import evaluate, figures

    df = F.build_feature_table() if df is None else df
    model = fit_lgbm(df)
    preds = pd.concat([naive_predictions(df), lgbm_predictions(model, df)], axis=1)
    pred = evaluate.update_predictions(df, preds)
    metrics = evaluate.save_metrics(evaluate.evaluate(pred))
    imp = feature_importance(model)
    fig = figures.fig_importance(imp)
    return {
        "model": model, "best_iteration": int(model.best_iteration_),
        "deterministic": check_determinism(df, model),
        "importance": imp, "metrics": metrics, "figure": fig,
    }


# ---------------------------------------------------------------- geliştirme denemesi (yalnızca doğrulama)
def last_obs_features(df: pd.DataFrame) -> pd.DataFrame:
    """D gününün tüm saatleri için tahmin anında bilinen en yeni gözlem: `last_obs` = D-1 23:00
    (saat h için ufuk h+1 sa) ve `last_obs_wow` = D-1 23:00 − D-8 23:00 (haftalık seviye değişimi).
    İkisi de ≤ D-1 23:00 veriye dayanır → gün öncesi kurguda sızıntı değildir."""
    y = df["load"]
    last = y[y.index.hour == 23]
    last.index = last.index.normalize() + pd.Timedelta(days=1)
    assert (last.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    day = df.index.normalize()
    out = pd.DataFrame({"last_obs": last.reindex(day).to_numpy(),
                        "last_obs_wow": (last - last.shift(7)).reindex(day).to_numpy()}, index=df.index)
    ok = out["last_obs"].notna()  # denetim: her satırdaki değer tam olarak D-1 23:00 gözlemi
    assert np.allclose(out.loc[ok, "last_obs"], y.reindex(day[ok] - pd.Timedelta(hours=1)).to_numpy())
    assert out.loc[df["warmup"] == 0].notna().all().all()  # 14 günlük ısınma yeterli
    return out


def ablation(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Plan özellikleri vs. + en yeni gözlem; aynı parametreler, erken durdurma ve skor yalnızca 2018."""
    from src import evaluate

    df = F.build_feature_table() if df is None else df
    d = pd.concat([df, last_obs_features(df)], axis=1)
    normal = evaluate.normal_day(df).loc[d["split"] == "val"]
    configs = {"plan": F.FEATURE_COLS, "+last_obs": F.FEATURE_COLS + LAST_OBS_COLS[:1],
               "+last_obs+wow": F.FEATURE_COLS + LAST_OBS_COLS}
    rows = []
    for name, cols in configs.items():
        m = fit_lgbm(d, cols=cols)
        X, y = F.xy(d, "val", cols)
        ape = (pd.Series(m.predict(X, num_iteration=m.best_iteration_), index=y.index) - y).abs() / y * 100
        h = ape.groupby(ape.index.hour).mean()
        rows.append({"config": name, "n_features": len(cols), "best_iteration": int(m.best_iteration_),
                     "val_mape": ape.mean(), "val_mape_normal": ape[normal.reindex(ape.index) == 1].mean(),
                     "val_mape_special": ape[normal.reindex(ape.index) == 0].mean(),
                     "val_mape_h00_05": h.loc[0:5].mean(), "val_mape_h09_15": h.loc[9:15].mean()})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(ABLATION_FILE, index=False)
    return out


def main() -> None:
    import sys
    from src import evaluate

    if "--ablation" in sys.argv:
        print(ablation().round(3).to_string(index=False))
        return
    out = run()
    print(f"LightGBM en iyi iterasyon: {out['best_iteration']} · deterministik: {out['deterministic']}")
    print(evaluate.markdown_table(out["metrics"]))
    print("\nÖzellik önemi (ilk 10, gain %):")
    print(out["importance"].head(10).round(1).to_string())
    print("Figür:", out["figure"])


if __name__ == "__main__":
    main()
