"""Tüm figürler için ortak stil ve SABİT model renkleri (oturumlar arası değişmez).

Renkler doğrulanmış kategorik paletten sabit sırayla alındı (CVD ayrımı ≥ 11,8 ΔE).
Açık tonlar (turuncu, turkuaz, sarı, pembe) beyaz zeminde 3:1'in altında kaldığı için
bu serilerde lejant veya doğrudan etiket zorunludur.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results/figures"

WIDTH_IN = 6.5
DPI = 300

INK = "#191919"        # birincil metin
INK2 = "#666666"       # ikincil metin (eksen, lejant)
GRID = "#e7e7e7"       # kılavuz çizgisi
AXIS = "#c2c2c2"       # taban çizgisi / eksen
SHADE = "#efefef"      # bölge gölgesi (koyu)
SHADE_LIGHT = "#f6f6f6"

# Model → renk (Oturum 3–5 figürleri bu sözlüğü kullanır; sıra değiştirilmez)
MODEL_COLORS = {
    "actual": INK,          # Gerçekleşen tüketim
    "lgbm": "#257de0",      # 1 mavi
    "official": "#f47230",  # 2 turuncu — EPİAŞ resmî Yük Tahmin Planı
    "gru": "#00b894",       # 3 turkuaz
    "lstm": "#f2a600",      # 4 sarı
    "naive168": "#ee7fac",  # 5 pembe
    "naive24": "#008a17",   # 6 yeşil
}
MODEL_LABELS = {
    "actual": "Gerçekleşen", "lgbm": "LightGBM", "official": "Resmî plan (EPİAŞ)",
    "gru": "GRU", "lstm": "LSTM", "naive168": "Naive-168 (geçen hafta)", "naive24": "Naive-24 (dün)",
}
# EDA kategorileri (ayrı figürlerde; aynı sabit sıra)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Sıralı (büyüklük) rampası: mavi 100 → 700
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "axes.labelsize": 8, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 7.5, "legend.labelcolor": INK2,
        "lines.linewidth": 1.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "text.color": INK, "figure.dpi": 100, "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def fig(height_in: float, **kw):
    setup()
    return plt.subplots(figsize=(WIDTH_IN, height_in), **kw)


def save(f, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    f.savefig(p)
    plt.close(f)
    return p


def tr_axis(axis) -> None:
    """Eksen sayılarında ondalık virgül (ör. 0,8)."""
    from matplotlib.ticker import FuncFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))


def tr_num(x: float, nd: int = 1) -> str:
    """Türkçe sayı biçimi: binlik nokta, ondalık virgül."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")
