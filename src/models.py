"""Taban çizgileri ve LightGBM (Oturum 3).

- naive-24  : dünün aynı saati      (= `lag_24`)
- naive-168 : geçen haftanın aynı saati (= `lag_168`)
- LightGBM  : tek global model; her satır bir hedef saat, özellikler `features.FEATURE_COLS`
              (takvim + ≥24 sa gecikmeler). Hedef saatin `hour` özelliği ufku da belirlediği
              için tek model 24 çıktıyı doğrudan üretir. Erken durdurma 2018 doğrulama yılında.

Kullanım (repo kökünden):  python -m src.models
Çıktı: results/predictions.csv, results/metrics.csv, results/figures/06_ozellik_onemi.png
"""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import features as F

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


def fit_lgbm(df: pd.DataFrame, params: dict | None = None) -> lgb.LGBMRegressor:
    X_tr, y_tr = F.xy(df, "train")
    X_va, y_va = F.xy(df, "val")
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


def main() -> None:
    from src import evaluate

    out = run()
    print(f"LightGBM en iyi iterasyon: {out['best_iteration']} · deterministik: {out['deterministic']}")
    print(evaluate.markdown_table(out["metrics"]))
    print("\nÖzellik önemi (ilk 10, gain %):")
    print(out["importance"].head(10).round(1).to_string())
    print("Figür:", out["figure"])


if __name__ == "__main__":
    main()
