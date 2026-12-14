"""Değerlendirme ve hata analizi (Oturum 5). Yeniden eğitim yok.

Girdi yalnızca `results/predictions.csv`; gün tipleri önceden bilinen takvimden (`features.calendar_features`)
türetilir. Maske `evaluate.evaluate` ile aynıdır (resmî planın eksik saatleri tüm modellerde dışarıda).
Derin modellerde (GRU, LSTM) her kırılım tohum başına hesaplanır; ortalama ve standart sapma verilir.
Haftalık figürdeki GRU eğrisi ise 3 tohumun tahmin ortalamasıdır.

Çıktılar
- Figürler: `08_saat_bazli_hata.png`, `09_gun_tipi_hata.png`, `10_covid_2020.png`, `11_test_haftalari.png`
- Tablolar: `results/error_by_hour.csv`, `error_by_daytype.csv`, `error_2020_monthly.csv`, `worst_days.csv`,
  `dm_tests.csv`; özet `results/error_analysis.md`

Kullanım (repo kökünden):  python -m src.analysis
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats

from src import evaluate, features, viz
from src.viz import INK, INK2, MODEL_COLORS, MODEL_LABELS, SHADE, SHADE_LIGHT, tr_num

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

MODELS = ["naive24", "naive168", "official", "lgbm", "gru", "lstm"]
MAIN = ["official", "lgbm", "gru", "lstm"]  # gün tipi ve haftalık figürlerde
DAY_TYPES = ["Hafta içi", "Cumartesi", "Pazar", "Bayram ±3 gün", "Tatil, arife, köprü", "Bayram günü"]
MONTHS_TR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
DOW_TR = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
BAYRAM_WEEK = ("2019-08-07", "2019-08-19")  # Kurban Bayramı 2019 (uzatmasız): 08-10 arife, 08-11..14 bayram
DM_PAIRS = [("lgbm", "official"), ("lgbm", "gru"), ("lgbm", "lstm"), ("gru", "official"), ("lstm", "official")]


# ---------------------------------------------------------------- veri
def load() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Tahminler (yalnızca geçerli saatler) ve model → sütun grupları."""
    pred = evaluate.load_predictions()
    mcols = ["official"] + [c for c in pred.columns if c not in evaluate.BASE_COLS]
    valid = pred["official"].notna() & pred[mcols].notna().all(axis=1)
    groups = evaluate.model_groups(mcols)
    return pred.loc[valid], {m: groups[m] for m in MODELS if m in groups}


def day_table(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Gün düzeyinde tip ve olası neden. Tipler `normal_day` ile tutarlı: ilk üç tip = normal günler."""
    cal = features.calendar_features(index)
    g = cal.groupby(index.normalize())
    d = pd.DataFrame({
        "dow": g["dow"].first(), "bayram": g["is_bayram"].max(), "offday": g["is_offday"].max(),
        "public": g["is_public_holiday"].max(), "half": g["is_half_day"].max(), "bridge": g["is_bridge"].max(),
        "window": g["bayram_window"].max(), "pre": g["bayram_pre"].max(), "post": g["bayram_post"].max(),
        "off_lag24": g["offday_lag24"].max(), "off_lag168": g["offday_lag168"].max(),
    })
    d["type"] = np.select(
        [d["bayram"] == 1, d["offday"] == 1, d["window"] == 1, d["dow"] == 5, d["dow"] == 6],
        ["Bayram günü", "Tatil, arife, köprü", "Bayram ±3 gün", "Cumartesi", "Pazar"], "Hafta içi")
    assert set(d["type"]) <= set(DAY_TYPES)
    # bayramın kaçıncı günü
    nth = pd.Series(0, index=d.index)
    run = 0
    for day, b in d["bayram"].items():
        run = run + 1 if b else 0
        nth[day] = run
    d["reason"] = np.select(
        [d["bayram"] == 1,
         (d["half"] == 1) & (d["bridge"] == 1), d["half"] == 1,
         (d["public"] == 1) | (d["bridge"] == 1),
         (d["off_lag24"] == 1) & (d["dow"] < 5),
         d["post"] == 1, d["pre"] == 1,
         d["off_lag168"] == 1],
        [nth.astype(str) + ". bayram günü",
         "Arife + idari izin (sabah)", "Arife (yarım gün)",
         "Resmî tatil / köprü",
         "Tatil sonrası ilk iş günü",
         "Bayram sonrası", "Bayram öncesi",
         "Geçen hafta aynı gün tatil (lag_168)"],
        "Normal gün")
    return d


def ape(pred: pd.DataFrame, col: str) -> pd.Series:
    return (pred[col] - pred["actual"]).abs() / pred["actual"] * 100


def breakdown(pred: pd.DataFrame, groups: dict, key: pd.Series, name: str) -> pd.DataFrame:
    """`key` (saatlik etiket) kırılımında MAPE ve MAE; çok tohumlu modellerde tohum ort. ± std."""
    rows = []
    for model, cols in groups.items():
        mape = pd.DataFrame({c: ape(pred, c).groupby(key).mean() for c in cols})
        mae = pd.DataFrame({c: (pred[c] - pred["actual"]).abs().groupby(key).mean() for c in cols})
        bias = pd.DataFrame({c: (pred[c] - pred["actual"]).groupby(key).mean() for c in cols})
        for k in mape.index:
            rows.append({name: k, "model": model, "n_hours": int((key == k).sum()), "n_seeds": len(cols),
                         "mape": mape.loc[k].mean(), "mape_std": mape.loc[k].std(ddof=1) if len(cols) > 1 else np.nan,
                         "mae": mae.loc[k].mean(), "bias": bias.loc[k].mean()})
    return pd.DataFrame(rows)


def wide(b: pd.DataFrame, name: str, col: str = "mape") -> pd.DataFrame:
    return b.pivot(index=name, columns="model", values=col)[[m for m in MODELS if m in set(b["model"])]]


# ---------------------------------------------------------------- kırılımlar
def by_hour(pred, groups):
    t = pred[pred["split"] == "test"]
    return breakdown(t, groups, pd.Series(t.index.hour, index=t.index), "hour")


def by_daytype(pred, groups, days):
    out = []
    for split in ("test", "val"):
        t = pred[pred["split"] == split]
        key = days["type"].reindex(t.index.normalize()).set_axis(t.index)
        b = breakdown(t, groups, key, "day_type")
        b["n_days"] = b["n_hours"] // 24
        b.insert(0, "split", split)
        out.append(b)
    b = pd.concat(out, ignore_index=True)
    order = {v: i for i, v in enumerate(DAY_TYPES)}
    return b.sort_values(["split", "day_type"], key=lambda s: s.map(order) if s.name == "day_type" else s,
                         ascending=[False, True], kind="stable").reset_index(drop=True)


def by_month_2020(pred, groups):
    s = pred[pred["split"] == "stress"]
    b = breakdown(s, groups, pd.Series(s.index.month, index=s.index), "month")
    t = pred[pred["split"] == "test"]
    e19 = t["actual"].groupby(t.index.month).mean()  # ortalama saatlik yük: 29 Şubat 2020 karşılaştırmayı bozmaz
    e20 = s["actual"].groupby(s.index.month).mean()
    b["consumption_change_vs_2019_pct"] = b["month"].map(100 * (e20 / e19 - 1))
    return b


def worst_days(pred, groups, days, n: int = 10) -> pd.DataFrame:
    """2019 testinde LightGBM'in günlük MAPE'si en yüksek `n` gün; diğer modellerle ve günlük enerji sapmasıyla."""
    t = pred[pred["split"] == "test"]
    day = t.index.normalize()
    daily = {}
    for model, cols in groups.items():
        daily[model] = pd.concat([ape(t, c).groupby(day).mean() for c in cols], axis=1).mean(axis=1)
    d = pd.DataFrame(daily)
    energy = t.groupby(day)[["actual"] + groups["lgbm"]].sum()
    top = d.sort_values("lgbm", ascending=False).head(n)
    out = pd.DataFrame({
        "date": top.index.strftime("%Y-%m-%d"),
        "dow": [DOW_TR[x.dayofweek] for x in top.index],
        "day_type": days.loc[top.index, "type"].to_numpy(),
        "reason": days.loc[top.index, "reason"].to_numpy(),
        "actual_gwh": (energy.loc[top.index, "actual"] / 1e3).round(1).to_numpy(),
        "lgbm_energy_error_pct": (100 * (energy.loc[top.index, groups["lgbm"][0]] / energy.loc[top.index, "actual"] - 1))
        .round(1).to_numpy(),
    })
    for m in MODELS:
        if m in top:
            out[f"{m}_mape"] = top[m].round(2).to_numpy()
    return out


# ---------------------------------------------------------------- Diebold–Mariano
def dm_test(d: np.ndarray, lag: int | None = None) -> tuple[float, float]:
    """Kayıp farkı dizisi `d` (A − B) için Harvey–Leybourne–Newbold düzeltmeli DM testi.
    Uzun dönem varyans Newey–West (Bartlett), gecikme ⌊T^(1/3)⌋ (≈ haftalık bağımlılığı kapsar).
    Negatif istatistik = A daha isabetli. p iki yönlü, t(T−1)."""
    d = np.asarray(d, float)
    T = len(d)
    L = int(np.floor(T ** (1 / 3))) if lag is None else lag
    u = d - d.mean()
    lrv = u @ u / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (u[k:] @ u[:-k]) / T
    dm = d.mean() / np.sqrt(lrv / T)
    h = 1  # günlük seri, bir gün öncesi tahmin
    dm *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=T - 1))


def dm_tests(pred, groups, days) -> pd.DataFrame:
    """2019 testinde model çiftleri; kayıp = günlük ortalama mutlak yüzde hata (gün içi bağımlılığı giderir).
    Çok tohumlu modellerde test her tohum için ayrı yapılır; en büyük (en temkinli) p raporlanır."""
    t = pred[pred["split"] == "test"]
    day = t.index.normalize()
    subset_of = (days["type"].isin(DAY_TYPES[:3])).map({True: "normal", False: "special"})
    rows = []
    for a, b in DM_PAIRS:
        for subset in ("all", "normal", "special"):
            res = []
            for ca in groups[a]:
                for cb in groups[b]:
                    la, lb = ape(t, ca).groupby(day).mean(), ape(t, cb).groupby(day).mean()
                    dd = la - lb
                    if subset != "all":
                        dd = dd[subset_of.reindex(dd.index) == subset]
                    res.append((*dm_test(dd.to_numpy()), dd.mean(), len(dd)))
            r = np.array(res)
            rows.append({"model_a": a, "model_b": b, "subset": subset, "n_days": int(r[0, 3]), "n_tests": len(r),
                         "mape_diff": r[:, 2].mean(), "dm_stat": r[:, 0].mean(),
                         "p_value_min": r[:, 1].min(), "p_value_max": r[:, 1].max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figürler
def _label(m: str) -> str:
    return MODEL_LABELS[m] + (" (3 tohum ort.)" if m in ("gru", "lstm") else "")


def fig_hour(bh: pd.DataFrame) -> Path:
    w = wide(bh, "hour")
    f, ax = viz.fig(2.7)
    for m in MODELS:
        weak = m.startswith("naive")
        ax.plot(w.index, w[m], color=MODEL_COLORS[m], lw=1.0 if weak else 1.7, alpha=0.75 if weak else 1.0,
                marker="o", ms=2.6 if weak else 3.2, mec="white", mew=0.5, label=_label(m), zorder=1 if weak else 2)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, None)
    viz.tr_axis(ax.yaxis)
    ax.set_xlabel("Hedef saat (tahmin 00:00'da yapılır; saat h → ufuk h+1 sa)")
    ax.set_ylabel("MAPE (%), 2019 test")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, handlelength=1.6, columnspacing=1.4)
    ax.set_title("Saat bazında hata: ilk saatlerde derin modeller, gün içinde LightGBM önde")
    return viz.save(f, "08_saat_bazli_hata.png")


def fig_daytype(bd: pd.DataFrame) -> Path:
    b = bd[bd["split"] == "test"]
    w = wide(b, "day_type").reindex(DAY_TYPES)
    sd = wide(b, "day_type", "mape_std").reindex(DAY_TYPES)
    n = b.drop_duplicates("day_type").set_index("day_type")["n_days"].reindex(DAY_TYPES)
    f, ax = viz.fig(2.8)
    k = len(MAIN)
    slot = 0.8 / k
    x = np.arange(len(DAY_TYPES))
    for i, m in enumerate(MAIN):
        xs = x - 0.4 + slot * (i + 0.5)
        ax.bar(xs, w[m], width=slot * 0.86, color=MODEL_COLORS[m], lw=0, label=_label(m))
        if m in ("gru", "lstm"):
            ax.errorbar(xs, w[m], yerr=sd[m], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2)
        top = w[m] + (sd[m].fillna(0) if m in ("gru", "lstm") else 0)
        for xi, v, yt, t in zip(xs, w[m], top, DAY_TYPES):  # yalnızca tatil ve bayram gruplarında değer etiketi
            if t in DAY_TYPES[4:]:
                ax.text(xi, yt + 0.2, tr_num(v, 1), ha="center", va="bottom", fontsize=6.3, color=INK2)
    ticks = {"Bayram ±3 gün": "Bayram\n±3 gün", "Tatil, arife, köprü": "Tatil, arife,\nköprü"}
    ax.set_xticks(x, [f"{ticks.get(t, t)}\n({int(c)} gün)" for t, c in zip(DAY_TYPES, n)])
    ax.tick_params(axis="x", labelsize=7, labelcolor=INK)
    ax.set_ylim(0, (w[MAIN] + sd[MAIN].fillna(0)).max().max() * 1.22)
    viz.tr_axis(ax.yaxis)
    ax.set_ylabel("MAPE (%), 2019 test")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2, handlelength=1.0, columnspacing=1.2)
    ax.set_title("Gün tipine göre hata: özel günlerde resmî plan önde")
    return viz.save(f, "09_gun_tipi_hata.png")


def fig_covid(bm: pd.DataFrame) -> Path:
    w = wide(bm, "month")
    chg = bm.drop_duplicates("month").set_index("month")["consumption_change_vs_2019_pct"]
    viz.setup()
    import matplotlib.pyplot as plt
    f, (a1, a2) = plt.subplots(2, 1, figsize=(viz.WIDTH_IN, 3.5), sharex=True,
                               gridspec_kw={"height_ratios": [1, 2.1], "hspace": 0.28})
    x = np.arange(1, 13)
    for ax in (a1, a2):
        ax.axvspan(3.5, 5.5, color=SHADE, lw=0, zorder=0)
        ax.grid(axis="x", visible=False)
    a1.bar(x, chg.reindex(x), width=0.62, color="#8c8c8c", lw=0)
    a1.axhline(0, color=INK2, lw=0.6)
    for xi, v in zip(x, chg.reindex(x)):
        if v < -5:
            a1.text(xi, v - 0.6, _signed_pct(v), ha="center", va="top", fontsize=6.5, color=INK2)
    a1.set_ylim(min(chg.min() * 1.45, -5), max(chg.max() * 1.6, 3))
    viz.tr_axis(a1.yaxis)
    a1.set_ylabel("Tüketim\n2019'a göre (%)")
    a1.set_title("2020 COVID stres testi: aylık tüketim değişimi ve model hatası")
    a1.text(4.5, 0.97, "Nisan–Mayıs\nkısıtlamalar", transform=a1.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.5, color=INK2)
    for m in ["naive168", "official", "lgbm", "gru", "lstm"]:
        weak = m.startswith("naive")
        a2.plot(x, w[m], color=MODEL_COLORS[m], lw=1.0 if weak else 1.7, alpha=0.75 if weak else 1,
                marker="o", ms=2.8 if weak else 3.4, mec="white", mew=0.5, label=_label(m))
    a2.set_ylim(0, None)
    viz.tr_axis(a2.yaxis)
    a2.set_ylabel("MAPE (%), 2020")
    a2.set_xticks(x, MONTHS_TR)
    a2.set_xlim(0.5, 12.5)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, handlelength=1.6, columnspacing=1.4)
    return viz.save(f, "10_covid_2020.png")


def typical_week(pred: pd.DataFrame) -> tuple[pd.Timestamp, float, float]:
    """Tamamen normal günlerden oluşan Pzt–Paz haftalar içinde LightGBM MAPE'si medyana en yakın hafta
    (veriye dayalı, seçici olmayan örnek)."""
    t = pred[pred["split"] == "test"]
    e = pd.DataFrame({"ape": ape(t, "lgbm"), "normal": t["normal_day"], "w": t.index.to_period("W-SUN")})
    g = e.groupby("w").agg(ape=("ape", "mean"), normal=("normal", "min"), n=("ape", "size"))
    g = g[(g["normal"] == 1) & (g["n"] == 168)]
    med = g["ape"].median()
    best = (g["ape"] - med).abs().idxmin()
    return best.start_time, float(g.loc[best, "ape"]), float(med)


def fig_weeks(pred: pd.DataFrame, groups: dict, days: pd.DataFrame, week_start: pd.Timestamp) -> Path:
    viz.setup()
    import matplotlib.pyplot as plt
    p = pred.copy()
    for m in ("gru", "lstm"):
        p[m] = p[groups[m]].mean(axis=1)
    f, axes = plt.subplots(2, 1, figsize=(viz.WIDTH_IN, 4.4), gridspec_kw={"hspace": 0.42})
    windows = [(week_start, week_start + pd.Timedelta(days=7), "a) Tipik normal hafta"),
               (pd.Timestamp(BAYRAM_WEEK[0]), pd.Timestamp(BAYRAM_WEEK[1]), "b) Kurban Bayramı 2019")]
    for ax, (a, b, title) in zip(axes, windows):
        w = p.loc[a: b - pd.Timedelta(hours=1)]
        mape = {m: float(ape(w, m).mean()) for m in ("official", "lgbm")}
        dd = days.loc[a: b - pd.Timedelta(days=1)]
        for day, r in dd.iterrows():
            if r["bayram"]:
                ax.axvspan(day, day + pd.Timedelta(days=1), color=SHADE, lw=0, zorder=0)
            elif r["half"]:
                ax.axvspan(day + pd.Timedelta(hours=13), day + pd.Timedelta(days=1), color=SHADE, lw=0, zorder=0)
        if dd["bayram"].any():
            first = dd.index[dd["bayram"] == 1][0]
            ax.text(first + pd.Timedelta(days=2), 0.985, "Bayram (gri; arife 13:00'ten)", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=6.5, color=INK2)
        for m in ("official", "lgbm", "gru"):
            ax.plot(w.index, w[m] / 1e3, color=MODEL_COLORS[m], lw=0.95, label=_label(m))
        ax.plot(w.index, w["actual"] / 1e3, color=MODEL_COLORS["actual"], lw=1.2, label=MODEL_LABELS["actual"])
        ax.set_xlim(a, b)
        lo, hi = (w[["actual", "official", "lgbm", "gru"]].min().min() / 1e3,
                  w[["actual", "official", "lgbm", "gru"]].max().max() / 1e3)
        ax.set_ylim(lo - 1, hi + (5 if ax is axes[1] else 1.5))
        viz.tr_axis(ax.yaxis)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Saatlik yük (GW)")
        ax.set_title(f"{title}, {a:%d.%m}–{(b - pd.Timedelta(days=1)):%d.%m.%Y} · MAPE: LightGBM "
                     f"%{tr_num(mape['lgbm'], 2)}, resmî %{tr_num(mape['official'], 2)}")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=4, handlelength=1.4, columnspacing=1.4)
    return viz.save(f, "11_test_haftalari.png")


# ---------------------------------------------------------------- özet
def _p(x: float) -> str:
    return "%" + tr_num(x, 2)


def _signed_pct(x: float, nd: int = 1) -> str:
    return ("−" if x < 0 else "+") + "%" + tr_num(abs(x), nd)


def _md_table(df: pd.DataFrame, index_name: str, fmt=_p) -> str:
    cols = [MODEL_LABELS.get(c, c) for c in df.columns]
    lines = ["| " + index_name + " | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, r in df.iterrows():
        lines.append(f"| {k} | " + " | ".join(fmt(v) for v in r) + " |")
    return "\n".join(lines)


def summary_md(bh, bd, bm, wd, dm, week) -> str:
    h = wide(bh, "hour")
    early, mid = h.loc[0:5].mean(), h.loc[9:15].mean()
    hz = pd.DataFrame({"00–05 (ufuk 1–6 sa)": early, "09–15 (ufuk 10–16 sa)": mid, "Tüm gün": h.mean()}).T
    d = wide(bd[bd["split"] == "test"], "day_type").reindex(DAY_TYPES)
    n = bd[bd["split"] == "test"].drop_duplicates("day_type").set_index("day_type")["n_days"]
    d.index = [f"{t} ({int(n[t])} gün)" for t in d.index]
    bias = wide(bd[bd["split"] == "test"], "day_type", "bias").reindex(DAY_TYPES)[MAIN]
    bias.index = d.index
    mo = wide(bm, "month")
    chg = bm.drop_duplicates("month").set_index("month")["consumption_change_vs_2019_pct"]
    mo.insert(0, "consumption", chg)
    mo.index = [MONTHS_TR[i - 1] for i in mo.index]
    mo_md = _md_table(mo.drop(columns="consumption"), "2020 ayı").split("\n")
    mo_md[0] = mo_md[0].replace("| 2020 ayı |", "| 2020 ayı | Tüketim (2019'a göre) |")
    mo_md[1] += "---|"
    mo_md[2:] = [r.replace(f"| {k} |", f"| {k} | {_signed_pct(c)} |", 1)
                 for r, k, c in zip(mo_md[2:], mo.index, mo["consumption"])]
    wl = ["| Tarih | Gün | Neden | Gerçekleşen (GWh) | LightGBM enerji sapması | LightGBM | Resmî | GRU | LSTM |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in wd.iterrows():
        wl.append(f"| {r['date']} | {r['dow']} | {r['reason']} | {tr_num(r['actual_gwh'], 1)} | "
                  f"{_signed_pct(r['lgbm_energy_error_pct'])} | {_p(r['lgbm_mape'])} | "
                  f"{_p(r['official_mape'])} | {_p(r['gru_mape'])} | {_p(r['lstm_mape'])} |")
    dl = ["| Karşılaştırma (A − B) | Alt küme | Gün | MAPE farkı (puan) | DM | p (en büyük) |", "|---|---|---|---|---|---|"]
    for _, r in dm.iterrows():
        dl.append(f"| {MODEL_LABELS[r['model_a']]} − {MODEL_LABELS[r['model_b']]} | {r['subset']} | {r['n_days']} | "
                  f"{tr_num(r['mape_diff'], 2).replace('-', '−')} | {tr_num(r['dm_stat'], 2).replace('-', '−')} | "
                  f"{'< 0,001' if r['p_value_max'] < 0.001 else tr_num(r['p_value_max'], 3)} |")
    return "\n".join([
        "# Hata analizi özeti (Oturum 5)",
        "",
        "Kaynak: `results/predictions.csv` (yeniden eğitim yok), `python -m src.analysis`. Derin modeller tohum başına "
        "hesaplanıp ortalandı. Ayrıntılı tablolar: `error_by_hour.csv`, `error_by_daytype.csv`, "
        "`error_2020_monthly.csv`, `worst_days.csv`, `dm_tests.csv`.",
        "",
        "## Saat (ufuk) kırılımı, 2019 test MAPE",
        "",
        _md_table(hz[[m for m in MODELS]], "Saatler"),
        "",
        "## Gün tipi kırılımı, 2019 test MAPE",
        "",
        "İlk üç tip normal günlerdir (`metrics.csv` > `normal`); son üçü özel günlerdir. *Bayram ±3 gün* = bayram "
        "penceresindeki tatil olmayan günler; arife ve köprüler *Tatil, arife, köprü* tipinde.",
        "",
        _md_table(d[[m for m in MODELS]], "Gün tipi"),
        "",
        "Ortalama sapma (tahmin − gerçekleşen, MWh): pozitif = fazla tahmin.",
        "",
        _md_table(bias, "Gün tipi", fmt=lambda v: tr_num(v, 0).replace("-", "−")),
        "",
        "## 2020 COVID stres testi, aylık MAPE",
        "",
        "\n".join(mo_md),
        "",
        "## 2019'da LightGBM'in en kötü 10 günü (günlük MAPE)",
        "",
        "\n".join(wl),
        "",
        "## Diebold–Mariano testleri (2019 test)",
        "",
        "Kayıp = günlük ortalama mutlak yüzde hata; HLN düzeltmeli DM, Newey–West gecikmesi ⌊T^(1/3)⌋. Negatif fark/DM = "
        "A daha isabetli. GRU/LSTM her tohum için ayrı test edildi; en büyük p verildi.",
        "",
        "\n".join(dl),
        "",
        f"Tipik normal hafta (figür 11a): {week[0]:%Y-%m-%d} haftası, LightGBM MAPE %{tr_num(week[1], 2)} "
        f"(tamamen normal 2019 haftalarının medyanı %{tr_num(week[2], 2)}).",
        "",
        *_ablation_md(),
    ])


def _ablation_md() -> list[str]:
    """`python -m src.models --ablation` çıktısı varsa: LightGBM'e en yeni gözlem (yalnızca 2018 doğrulama)."""
    f = RES / "lgbm_ablation.csv"
    if not f.exists():
        return []
    a = pd.read_csv(f)
    lines = ["## Geliştirme denemesi: LightGBM + en yeni gözlem (yalnızca 2018 doğrulama)", "",
             "Hipotez saat kırılımından doğdu; ana model değişmedi, test yılı bu karşılaştırmada kullanılmadı. "
             "`last_obs` = D-1 23:00 gözlemi, `wow` = D-1 23:00 − D-8 23:00.", "",
             "| Yapılandırma | Özellik | En iyi iterasyon | Doğr. MAPE | Normal gün | Özel gün | 00–05 | 09–15 |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in a.iterrows():
        lines.append(f"| {r['config']} | {r['n_features']} | {r['best_iteration']} | " + " | ".join(
            _p(r[c]) for c in ["val_mape", "val_mape_normal", "val_mape_special", "val_mape_h00_05", "val_mape_h09_15"])
            + " |")
    return lines + [""]


def run() -> dict:
    pred, groups = load()
    days = day_table(pred.index)
    bh, bd, bm = by_hour(pred, groups), by_daytype(pred, groups, days), by_month_2020(pred, groups)
    wd, dm = worst_days(pred, groups, days), dm_tests(pred, groups, days)
    week = typical_week(pred)
    r3 = {"mape": 3, "mape_std": 3, "mae": 1, "bias": 1, "consumption_change_vs_2019_pct": 2}
    bh.round(r3).to_csv(RES / "error_by_hour.csv", index=False)
    bd.round(r3).to_csv(RES / "error_by_daytype.csv", index=False)
    bm.round(r3).to_csv(RES / "error_2020_monthly.csv", index=False)
    wd.to_csv(RES / "worst_days.csv", index=False)
    dm.round({"mape_diff": 3, "dm_stat": 3, "p_value_min": 6, "p_value_max": 6}).to_csv(RES / "dm_tests.csv", index=False)
    figs = [fig_hour(bh), fig_daytype(bd), fig_covid(bm), fig_weeks(pred, groups, days, week[0])]
    md = summary_md(bh, bd, bm, wd, dm, week)
    (RES / "error_analysis.md").write_text(md, encoding="utf-8")
    return {"by_hour": bh, "by_daytype": bd, "by_month_2020": bm, "worst_days": wd, "dm": dm,
            "typical_week": week, "figures": figs, "summary": md}


if __name__ == "__main__":
    out = run()
    print(out["summary"])
    print("Figürler:", *[str(p.relative_to(ROOT)) for p in out["figures"]], sep="\n  ")
