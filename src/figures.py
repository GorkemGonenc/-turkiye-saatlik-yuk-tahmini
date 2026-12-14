"""Model sonuç figürleri (Oturum 3–5). Stil ve sabit model renkleri `src/viz.py`'den gelir.

06 özellik önemi (LightGBM) · 07 GRU/LSTM eğitim eğrileri
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from src import viz
from src.viz import INK, INK2, MODEL_COLORS, MODEL_LABELS, tr_num

# Özellik adlarının rapor için okunur karşılıkları
FEATURE_LABELS = {
    "lag_24": "Dün aynı saat (lag_24)", "lag_48": "2 gün önce (lag_48)", "lag_72": "3 gün önce (lag_72)",
    "lag_168": "Geçen hafta aynı saat (lag_168)", "lag_336": "2 hafta önce (lag_336)",
    "roll_mean_24": "Son 24 sa ortalama", "roll_std_24": "Son 24 sa std",
    "roll_mean_168": "Son 168 sa ortalama", "roll_std_168": "Son 168 sa std",
    "hour": "Saat", "dow": "Haftanın günü", "month": "Ay", "is_weekend": "Hafta sonu",
    "hour_sin": "Saat (sin)", "hour_cos": "Saat (cos)", "dow_sin": "Gün (sin)", "dow_cos": "Gün (cos)",
    "doy_sin": "Yılın günü (sin)", "doy_cos": "Yılın günü (cos)",
    "is_public_holiday": "Resmî tatil", "is_half_day": "Yarım gün (arife)", "is_bridge": "Köprü (idari izin)",
    "is_offday": "Tatil (birleşik)", "is_bayram": "Bayram günü", "bayram_window": "Bayram ±3 gün",
    "bayram_pre": "Bayram öncesi", "bayram_post": "Bayram sonrası", "is_ramadan": "Ramazan",
    "offday_lag24": "Dün tatil miydi", "offday_lag168": "Geçen hafta tatil miydi",
}
LIGHT_BLUE = "#9dc8f7"  # SEQ_BLUE rampasının açık adımı: takvim özellikleri


def fig_importance(imp: pd.Series, top: int = 15) -> Path:
    """LightGBM kazanç önemi: ilk `top` özellik + kalanların toplamı. Gecikme/kayan = mavi, takvim = açık mavi."""
    from src.features import LAG_COLS

    head = imp.head(top)
    rest = imp.iloc[top:]
    labels = [FEATURE_LABELS.get(k, k) for k in head.index] + [f"Diğer {len(rest)} özellik"]
    vals = list(head.values) + [rest.sum()]
    colors = [MODEL_COLORS["lgbm"] if k in LAG_COLS else LIGHT_BLUE for k in head.index] + ["#c2c2c2"]

    f, ax = viz.fig(3.9)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=colors, linewidth=0)
    for yi, v in zip(y, vals):
        ax.text(v + 0.6, yi, "%" + tr_num(v, 1), va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelsize=7.5, labelcolor=INK)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("Toplam kazanç içindeki pay (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("LightGBM özellik önemi (kazanç)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MODEL_COLORS["lgbm"], label="Gecikme / kayan istatistik"),
                       Patch(color=LIGHT_BLUE, label="Takvim / tatil")],
              loc="lower right", ncol=1, handlelength=1.0)
    return viz.save(f, "06_ozellik_onemi.png")


def fig_training_curves(histories: dict[str, list[dict]]) -> Path:
    """GRU ve LSTM: her tohum için eğitim (kesikli) ve doğrulama (düz) Huber kaybı; en iyi epoch işaretli."""
    names = [m for m in ("gru", "lstm") if m in histories]
    f, axes = viz.fig(2.5, ncols=len(names), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        c = MODEL_COLORS[name]
        for i, h in enumerate(histories[name]):
            ep = np.arange(1, len(h["loss"]) + 1)
            ax.plot(ep, h["loss"], color=c, lw=1.0, ls=(0, (3, 2)), alpha=0.9,
                    label="Eğitim" if i == 0 else None)
            ax.plot(ep, h["val_loss"], color=c, lw=1.6, label="Doğrulama (2018)" if i == 0 else None)
            b = int(np.argmin(h["val_loss"]))
            ax.plot(b + 1, h["val_loss"][b], "o", ms=4.5, mfc="white", mec=INK, mew=1.0,
                    label="En iyi epoch" if i == 0 else None)
        ax.set_yscale("log")
        ax.set_yticks([0.02, 0.03, 0.05, 0.1, 0.2, 0.4])
        ax.yaxis.set_minor_formatter(NullFormatter())
        viz.tr_axis(ax.yaxis)
        ax.set_title(MODEL_LABELS[name] + f" ({len(histories[name])} tohum)")
        ax.set_xlabel("Epoch")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Huber kaybı (ölçekli, log)")
    return viz.save(f, "07_egitim_egrileri.png")
