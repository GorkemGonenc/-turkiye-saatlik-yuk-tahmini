"""GRU (ana derin model) ve LSTM (Oturum 4). Keras 3, TensorFlow backend.

Örnek = bir gün. Tahmin D günü 00:00'da yapılır:
- Dizi girdisi  : D-7 00:00 … D-1 23:00 (168 sa) × kanallar
                  [ölçekli yük, saat sin/cos, gün sin/cos, tatil bayrağı]
- Takvim girdisi: hedef günün önceden bilinen vektörü
                  [24 saatlik tatil bayrağı, haftanın günü one-hot, yılın günü sin/cos,
                   bayram / öncesi / sonrası, Ramazan, resmî tatil, arife, köprü]
- Çıktı         : D gününün 24 saatlik yükü (ölçekli) — doğrudan 24 çıktı.

    (168, 6) → GRU/LSTM(64) → Dropout(0,2) → [takvim vektörüyle concat] → Dense(24)

Huber kaybı, Adam(1e-3), batch 64, ≤100 epoch, 2018 doğrulamasında EarlyStopping(patience=8,
restore_best_weights=True). Ölçekleyici (ortalama/std) yalnızca 2016–2017 eğitim saatlerinden.
Her model 3 tohumla (42, 43, 44) eğitilir; `recurrent_dropout` kullanılmaz (tekrarlanabilirlik).

İki isteğe bağlı iyileştirme (`CONFIG`), yalnızca 2018 doğrulama MAPE'sine göre seçilir (`--ablation`):
- `level_norm`: her örnekte girdi penceresinin ortalama seviyesi yükten ve hedeften çıkarılır, tahmine
  geri eklenir (pencere düzeyinde normalizasyon; yıllık büyüme ve 2020 seviye kaymasına uyum).
- `reduce_lr`: doğrulama kaybı 4 epoch iyileşmezse öğrenme oranı yarıya iner (gürültülü platolar).

Kullanım (repo kökünden):
    python -m src.deep               # seçili CONFIG ile eğit, dosyaları yaz
    python -m src.deep --ablation    # 4 yapılandırma × 2 model × 3 tohum, yalnızca doğrulama MAPE
Çıktı: results/predictions.csv ve results/metrics.csv'ye `gru_s*`, `lstm_s*` sütunları,
results/deep_histories.json, results/figures/07_egitim_egrileri.png (ablasyon: results/deep_ablation.csv)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # C++ günlük gürültüsü (CUDA yok, sürüm notları); Python hataları görünür kalır



def _import_keras_quietly():
    """TensorFlow, günlük sistemi başlamadan önce C++ bilgi satırları (oneDNN) yazar; bunlar notebook'ta
    hata gibi görünür. Yalnızca içe aktarma süresince işletim sistemi düzeyindeki stderr susturulur;
    Python istisnaları (ImportError vb.) etkilenmez."""
    import sys
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        import tensorflow  # noqa: F401
        import keras
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)
    return keras


keras = _import_keras_quietly()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HIST_FILE = ROOT / "results/deep_histories.json"

WINDOW = 168
HORIZON = 24
SEEDS = (42, 43, 44)
UNITS = 64
DROPOUT = 0.2
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 8
LR_PATIENCE = 4
ABLATION_FILE = ROOT / "results/deep_ablation.csv"
CONFIGS = {  # ad → (level_norm, reduce_lr); "plan" = Aşama 2 planındaki yapılandırma
    "plan": (False, False), "level_norm": (True, False), "reduce_lr": (False, True), "level_norm+reduce_lr": (True, True),
}
CONFIG = "plan"  # 2018 doğrulamasında GRU+LSTM ortalaması en iyi (%2,68; results/deep_ablation.csv)

SEQ_CHANNELS = ["load_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_offday"]
DAY_FLAGS = ["is_bayram", "bayram_pre", "bayram_post", "is_ramadan", "is_public_holiday", "is_half_day", "is_bridge"]


# ---------------------------------------------------------------- veri
def make_dataset(df: pd.DataFrame, level_norm: bool = False) -> dict:
    """Günlük örnekler. Dönen sözlük: bölme → (X_seq, X_cal, y_z, gün tarihleri, seviye) + ölçek parametreleri.
    `level_norm=True` ise her örnekte girdi penceresinin ortalaması (ölçekli) yükten ve hedeften çıkarılır."""
    assert len(df) % HORIZON == 0 and df.index[0].hour == 0
    train_load = df.loc[df["split"] == "train", "load"]
    mu, sd = float(train_load.mean()), float(train_load.std())  # yalnızca eğitim
    seq = df[SEQ_CHANNELS[1:]].astype("float32").copy()
    seq.insert(0, "load_z", ((df["load"] - mu) / sd).astype("float32"))
    seq = seq.to_numpy()
    y_z = seq[:, 0]
    off = df["is_offday"].to_numpy("float32")
    days = df.index[::HORIZON]

    origins = np.arange(WINDOW, len(df), HORIZON)  # D günü 00:00 satırları (ilk 7 gün girdi için)
    X_seq = np.stack([seq[o - WINDOW:o] for o in origins])
    Y = np.stack([y_z[o:o + HORIZON] for o in origins])
    level = X_seq[:, :, 0].mean(axis=1) if level_norm else np.zeros(len(origins), "float32")
    X_seq[:, :, 0] -= level[:, None]
    Y = Y - level[:, None]
    dow = df["dow"].to_numpy()[origins]
    doy = np.asarray(df.index[origins].dayofyear - 1)
    day_level = df[DAY_FLAGS].groupby(df.index.normalize()).max().to_numpy("float32")[origins // HORIZON]
    X_cal = np.concatenate([
        np.stack([off[o:o + HORIZON] for o in origins]),
        np.eye(7, dtype="float32")[dow],
        np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], axis=1).astype("float32"),
        day_level,
    ], axis=1)
    # Sızıntı denetimi: girdinin son saati hedef günün başlangıcından önce
    last_in = df.index[origins - 1]
    assert (last_in < df.index[origins]).all() and (df.index[origins].hour == 0).all()
    split = df["split"].to_numpy()[origins]
    out = {"mu": mu, "sd": sd, "n_cal": X_cal.shape[1], "level_norm": level_norm}
    for s in F.SPLITS:
        m = split == s
        out[s] = (X_seq[m], X_cal[m], Y[m], days[origins // HORIZON][m], level[m])
    return out


# ---------------------------------------------------------------- model
def build_model(kind: str, n_cal: int) -> keras.Model:
    rnn = {"gru": keras.layers.GRU, "lstm": keras.layers.LSTM}[kind]
    seq_in = keras.Input((WINDOW, len(SEQ_CHANNELS)), name="gecmis_168sa")
    cal_in = keras.Input((n_cal,), name="hedef_gun_takvim")
    h = rnn(UNITS, name=kind)(seq_in)
    h = keras.layers.Dropout(DROPOUT)(h)
    z = keras.layers.Concatenate()([h, cal_in])
    out = keras.layers.Dense(HORIZON, name="saat_00_23")(z)
    model = keras.Model([seq_in, cal_in], out, name=kind)
    model.compile(optimizer=keras.optimizers.Adam(LR), loss=keras.losses.Huber())
    return model


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(seed)  # python, numpy, backend
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()


def train(kind: str, seed: int, ds: dict, epochs: int = MAX_EPOCHS, reduce_lr: bool = False) -> tuple[keras.Model, dict]:
    set_seed(seed)
    model = build_model(kind, ds["n_cal"])
    Xs, Xc, Y = ds["train"][:3]
    Vs, Vc, VY = ds["val"][:3]
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
    if reduce_lr:
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=LR_PATIENCE, min_lr=1e-5))
    t0 = time.time()
    h = model.fit([Xs, Xc], Y, validation_data=([Vs, Vc], VY), batch_size=BATCH, epochs=epochs,
                  shuffle=True, callbacks=cbs, verbose=0)
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items() if k in ("loss", "val_loss")}
    hist.update(best_epoch=int(np.argmin(hist["val_loss"])) + 1, epochs_run=len(hist["loss"]),
                seconds=round(time.time() - t0, 1), seed=seed)
    return model, hist


def predict_hourly(model: keras.Model, ds: dict, splits=("val", "test", "stress")) -> pd.Series:
    """Tahminleri saatlik zaman damgalarına ve MWh ölçeğine geri çevir."""
    parts = []
    for s in splits:
        Xs, Xc, _, days, level = ds[s]
        # doğrudan çağrı: predict() her yeni modelde tf.function'ı yeniden izler (uyarı + gereksiz süre)
        p = (np.asarray(model([Xs, Xc], training=False)) + level[:, None]) * ds["sd"] + ds["mu"]
        idx = (days.values[:, None] + pd.to_timedelta(np.arange(HORIZON), "h").values[None, :]).ravel()
        parts.append(pd.Series(p.ravel(), index=pd.DatetimeIndex(idx)))
    return pd.concat(parts)


def check_reproducible(ds: dict, kind: str = "gru", seed: int = 42, epochs: int = 2) -> bool:
    """Aynı tohumla iki kısa eğitim birebir aynı tahmini vermeli."""
    a = predict_hourly(train(kind, seed, ds, epochs)[0], ds, ("val",))
    b = predict_hourly(train(kind, seed, ds, epochs)[0], ds, ("val",))
    return bool(np.array_equal(a.to_numpy(), b.to_numpy()))


def val_mape(pred: pd.Series, df: pd.DataFrame) -> float:
    y = df["load"].reindex(pred.index)
    return float(100 * ((pred - y).abs() / y).mean())


def ablation(df: pd.DataFrame | None = None, configs=CONFIGS, kinds=("gru", "lstm"), seeds=SEEDS) -> pd.DataFrame:
    """Yapılandırma seçimi: YALNIZCA 2018 doğrulama MAPE'si hesaplanır (test yılı görülmez)."""
    df = F.build_feature_table() if df is None else df
    rows = []
    for name, (level_norm, reduce_lr) in configs.items():
        ds = make_dataset(df, level_norm)
        for kind in kinds:
            for seed in seeds:
                model, hist = train(kind, seed, ds, reduce_lr=reduce_lr)
                rows.append({"config": name, "model": kind, "seed": seed,
                             "val_mape": round(val_mape(predict_hourly(model, ds, ("val",)), df), 3),
                             "best_epoch": hist["best_epoch"], "epochs_run": hist["epochs_run"]})
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ABLATION_FILE, index=False)
    return out


def ablation_summary(ab: pd.DataFrame) -> pd.DataFrame:
    g = ab.groupby(["config", "model"], sort=False)["val_mape"].agg(["mean", "std"]).unstack("model")
    g.columns = [f"{m}_{s}" for s, m in g.columns]
    g["ortalama"] = ab.groupby("config", sort=False)["val_mape"].mean()
    return g.round(3)


# ---------------------------------------------------------------- hat
def run(df: pd.DataFrame | None = None, kinds=("gru", "lstm"), seeds=SEEDS, epochs: int = MAX_EPOCHS,
        config: str = CONFIG) -> dict:
    from src import evaluate, figures

    df = F.build_feature_table() if df is None else df
    level_norm, reduce_lr = CONFIGS[config]
    ds = make_dataset(df, level_norm)
    reproducible = check_reproducible(ds)
    preds, histories = {}, {k: [] for k in kinds}
    for kind in kinds:
        for seed in seeds:
            model, hist = train(kind, seed, ds, epochs, reduce_lr)
            preds[f"{kind}_s{seed}"] = predict_hourly(model, ds)
            histories[kind].append(hist)
            print(f"{kind.upper()} tohum {seed}: en iyi epoch {hist['best_epoch']}/{hist['epochs_run']}, "
                  f"{hist['seconds']} sn", flush=True)
    pred = evaluate.update_predictions(df, pd.DataFrame(preds))
    metrics = evaluate.save_metrics(evaluate.evaluate(pred))
    HIST_FILE.write_text(json.dumps(histories, indent=1), encoding="utf-8")
    fig = figures.fig_training_curves(histories)
    sizes = {s: int(len(ds[s][0])) for s in F.SPLITS}
    params = {k: int(build_model(k, ds["n_cal"]).count_params()) for k in kinds}
    return {"histories": histories, "metrics": metrics, "figure": fig, "reproducible": reproducible,
            "samples": sizes, "params": params, "config": config}


def main() -> None:
    import sys
    from src import evaluate

    if "--ablation" in sys.argv:
        print(ablation_summary(ablation()).to_string())
        return
    out = run()
    print("Yapılandırma:", out["config"], "| örnek sayısı (gün):", out["samples"], "| parametre:", out["params"],
          "| tekrarlanabilir:", out["reproducible"])
    print(evaluate.markdown_table(out["metrics"]))
    print("Figür:", out["figure"])


if __name__ == "__main__":
    main()
