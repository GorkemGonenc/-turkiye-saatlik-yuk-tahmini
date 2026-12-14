"""Keşifsel veri analizi: figürler (results/figures/0*.png) ve sayısal özet (results/eda_summary.*).

Tasarım kararlarını test yılından etkilenmeden almak için profil, ısı haritası ve otokorelasyon
yalnızca 2016–2018 (eğitim + doğrulama) üzerinden hesaplanır. Genel seri figürü tüm dönemi gösterir;
2019–2020 sayıları yalnızca betimleyici olarak özete girer.

Kullanım (repo kökünden):  python -m src.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from src import features as F
from src import viz
from src.viz import INK, INK2, MODEL_COLORS, MODEL_LABELS, SHADE, SHADE_LIGHT, tr_num

ROOT = Path(__file__).resolve().parents[1]
EDA_YEARS = slice("2016", "2018")
DAY_TYPES = ["Hafta içi", "Cumartesi", "Pazar", "Bayram günü"]
MONTHS_TR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]


# ---------------------------------------------------------------- yardımcılar
def daily_table(df: pd.DataFrame) -> pd.DataFrame:
    """Günlük enerji (GWh) ve gün tipi. `normal` = tatil/arife/köprü/bayram penceresi dışı."""
    g = df.groupby(df.index.normalize())
    d = pd.DataFrame({
        "gwh": g["load"].sum() / 1e3,
        "dow": g["dow"].first(),
        "offday": g["is_offday"].max(),
        "bayram": g["is_bayram"].max(),
        "half": g["is_half_day"].max(),
        "bridge": g["is_bridge"].max(),
        "public": g["is_public_holiday"].max(),
        "window": g["bayram_window"].max(),
        "ramadan": g["is_ramadan"].max(),
    })
    d["normal"] = (d["offday"] == 0) & (d["window"] == 0)
    d["type"] = np.select(
        [d["bayram"] == 1, ~d["normal"], d["dow"] == 5, d["dow"] == 6],
        ["Bayram günü", "Diğer tatil/pencere", "Cumartesi", "Pazar"], "Hafta içi")
    return d


def same_weekday_ratio(d: pd.DataFrame) -> pd.Series:
    """Günlük enerji / aynı hafta gününün ±1–2 hafta komşu normal günlerinin medyanı."""
    ref = pd.Series(np.nan, index=d.index)
    gwh, normal = d["gwh"], d["normal"]
    for day in d.index:
        cand = [day + pd.Timedelta(weeks=k) for k in (-2, -1, 1, 2)]
        vals = [gwh[c] for c in cand if c in gwh.index and normal[c]]
        if vals:
            ref[day] = np.median(vals)
    return gwh / ref


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return r / r[0]


def _shade(ax, a, b, color, label=None, y=0.985):
    ax.axvspan(a, b, color=color, lw=0, zorder=0)
    if label:
        ax.text(a + (b - a) / 2, y, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7, color=INK2)


# ---------------------------------------------------------------- figürler
def fig_overview(df: pd.DataFrame) -> Path:
    daily = df["load"].resample("D").mean() / 1e3
    f, ax = viz.fig(2.6)
    spans = {"train": "Eğitim (2016–2017)", "val": "Doğrulama (2018)", "test": "Test (2019)",
             "stress": "Stres testi (2020)"}
    for i, (k, (a, b)) in enumerate(F.SPLITS.items()):
        _shade(ax, pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1),
               SHADE_LIGHT if i % 2 == 0 else SHADE, spans[k])
    ax.plot(daily.index, daily.values, color=MODEL_COLORS["lgbm"], lw=0.6)
    ax.set_ylabel("Günlük ortalama yük (GW)")
    viz.tr_axis(ax.yaxis)
    ax.set_xlim(daily.index[0], daily.index[-1] + pd.Timedelta(days=1))
    ax.set_ylim(daily.min() - 1, daily.max() + 3.2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="x", visible=False)
    # iki not: bir bayram dibi ve COVID kapanması
    leader = dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=1)
    kb = daily.loc["2018-08-15":"2018-08-31"].idxmin()
    ax.annotate("Kurban Bayramı 2018", xy=(kb, daily[kb]), xytext=(pd.Timestamp("2018-05-15"), 20.0),
                fontsize=7, color=INK2, ha="right", va="center", arrowprops=leader)
    cv = daily.loc["2020-04-01":"2020-04-30"].idxmin()
    ax.annotate("COVID kısıtlamaları", xy=(cv, daily[cv]), xytext=(pd.Timestamp("2019-12-01"), 20.0),
                fontsize=7, color=INK2, ha="right", va="center", arrowprops=leader)
    ax.set_title("Türkiye günlük ortalama elektrik yükü ve veri bölmeleri, 2016–2020")
    return viz.save(f, "01_seri_ve_bolmeler.png")


def fig_profiles(df: pd.DataFrame, d: pd.DataFrame) -> Path:
    e = df.loc[EDA_YEARS]
    dtype = d["type"].reindex(e.index.normalize()).to_numpy()
    prof = e.groupby([dtype, e.index.hour])["load"].mean().unstack(0) / 1e3
    f, ax = viz.fig(2.7)
    for i, t in enumerate(DAY_TYPES):
        ax.plot(prof.index, prof[t], color=viz.CATEGORICAL[i], lw=1.2, label=t)
        ax.plot(23, prof[t].iloc[-1], "o", ms=3.5, color=viz.CATEGORICAL[i], mec="white", mew=0.8)
        ax.text(23.4, prof[t].iloc[-1], t, va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, 27.2)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.spines["bottom"].set_bounds(0, 23)
    ax.set_xlabel("Saat")
    ax.set_ylabel("Ortalama yük (GW)")
    ax.set_ylim(prof.min().min() - 1, prof.max().max() + 1)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    viz.tr_axis(ax.yaxis)
    n = d.loc[EDA_YEARS, "type"].value_counts()
    ax.set_title("Gün tipine göre saatlik yük profili, 2016–2018")
    ax.text(0, -0.19, "Gün sayısı: " + ", ".join(f"{t.lower()} {n.get(t, 0)}" for t in DAY_TYPES)
            + ".\nDiğer resmî tatiller, arifeler, köprüler ve bayram öncesi/sonrası 3 gün dahil edilmedi.",
            transform=ax.transAxes, fontsize=6.5, color=INK2, va="top")
    return viz.save(f, "02_gun_tipi_profili.png")


def fig_heatmap(df: pd.DataFrame) -> Path:
    e = df.loc[EDA_YEARS]
    h = e.groupby([e.index.hour, e.index.month])["load"].mean().unstack() / 1e3
    f, ax = viz.fig(2.9)
    im = ax.imshow(h.values, aspect="auto", cmap=viz.SEQ_BLUE, origin="upper",
                   extent=(0.5, 12.5, 23.5, -0.5), interpolation="nearest")
    ax.grid(False)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTHS_TR)
    ax.set_yticks(range(0, 24, 3))
    ax.set_yticklabels([f"{x:02d}:00" for x in range(0, 24, 3)])
    ax.set_ylabel("Saat")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    cb = f.colorbar(im, ax=ax, pad=0.015, fraction=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.set_label("Ortalama yük (GW)", color=INK2, fontsize=7.5)
    ax.set_title("Saat × ay ortalama yük, 2016–2018 (tüm günler)")
    return viz.save(f, "03_saat_ay_isi_haritasi.png")


def fig_bayram(df: pd.DataFrame) -> tuple[Path, dict]:
    a, b = pd.Timestamp("2018-08-13"), pd.Timestamp("2018-09-03")
    w = df.loc[a: b - pd.Timedelta(hours=1)]
    y, n168 = w["load"] / 1e3, w["lag_168"] / 1e3
    f, ax = viz.fig(2.7)
    _shade(ax, pd.Timestamp("2018-08-20"), pd.Timestamp("2018-08-21"), SHADE_LIGHT)
    _shade(ax, pd.Timestamp("2018-08-21"), pd.Timestamp("2018-08-25"), SHADE)
    _shade(ax, pd.Timestamp("2018-08-20"), pd.Timestamp("2018-08-25"), (0, 0, 0, 0),
           "Kurban Bayramı\n(açık gri: arife + idari izin)")
    _shade(ax, pd.Timestamp("2018-08-30"), pd.Timestamp("2018-08-31"), SHADE_LIGHT, "Zafer\nBayramı")
    ax.plot(n168.index, n168.values, color=MODEL_COLORS["naive168"], lw=0.9, label=MODEL_LABELS["naive168"])
    ax.plot(y.index, y.values, color=MODEL_COLORS["actual"], lw=0.9, label=MODEL_LABELS["actual"])
    ax.set_xlim(a, b)
    ax.set_ylim(min(y.min(), n168.min()) - 1, max(y.max(), n168.max()) + 7)
    viz.tr_axis(ax.yaxis)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Saatlik yük (GW)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), ncols=1, handlelength=1.4)
    ax.set_title("Bayram etkisi: Kurban Bayramı 2018 ve “geçen hafta aynı saat” tahmini")

    ape = (w["lag_168"] - w["load"]).abs() / w["load"] * 100
    stats = {
        "window": f"{a:%Y-%m-%d}–{(b - pd.Timedelta(days=1)):%Y-%m-%d}",
        "naive168_mape_bayram_week_pct": round(float(ape.loc["2018-08-20":"2018-08-24"].mean()), 1),
        "naive168_mape_week_after_pct": round(float(ape.loc["2018-08-27":"2018-08-31"].mean()), 1),
        "naive168_mape_normal_week_before_pct": round(float(ape.loc["2018-08-13":"2018-08-17"].mean()), 1),
    }
    return viz.save(f, "04_bayram_etkisi_kurban2018.png"), stats


def fig_acf(df: pd.DataFrame) -> tuple[Path, dict]:
    x = df.loc[EDA_YEARS, "load"].to_numpy()
    r = acf(x, 400)
    f, ax = viz.fig(2.3)
    ax.axhline(0, color=viz.AXIS, lw=0.6)
    ax.plot(np.arange(len(r)), r, color=MODEL_COLORS["lgbm"], lw=1.0)
    for k, lab in ((24, "24 sa"), (168, "168 sa"), (336, "336 sa")):
        ax.plot(k, r[k], "o", ms=4, color=MODEL_COLORS["lgbm"], mec="white", mew=0.8, zorder=3)
        ax.annotate(f"{lab}: {tr_num(r[k], 2)}", (k, r[k]), xytext=(6, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7, color=INK2)
    ax.set_xlim(0, 400)
    ax.set_ylim(min(r.min(), 0) - 0.05, 1.12)
    ax.set_xticks([0, 24, 48, 72, 168, 336, 400])
    ax.set_xticklabels(["0", "24\n1 gün", "48", "72", "168\n1 hafta", "336\n2 hafta", "400"])
    ax.set_xlabel("Gecikme (saat)")
    ax.set_ylabel("Otokorelasyon")
    viz.tr_axis(ax.yaxis)
    ax.set_title("Saatlik yükün otokorelasyonu, 2016–2018")
    return viz.save(f, "05_otokorelasyon.png"), {f"acf_{k}": round(float(r[k]), 3) for k in (1, 24, 48, 72, 168, 336)}


# ---------------------------------------------------------------- özet
def summarize(df: pd.DataFrame, d: pd.DataFrame, bay: dict, ac: dict) -> dict:
    ratio = same_weekday_ratio(d)
    de = d.loc[EDA_YEARS]
    re_ = ratio.loc[EDA_YEARS]
    wk = de.loc[de["type"] == "Hafta içi", "gwh"].mean()
    workday = de["dow"] < 5
    cls = {
        "Bayram günü": de["bayram"] == 1,
        "Köprü (idari izin, tam gün)": (de["bridge"] == 1) & (de["half"] == 0) & (de["public"] == 0),
        "Arife (yarım gün, hafta içi)": (de["half"] == 1) & workday & (de["bayram"] == 0),
        "Tek günlük resmî tatil (hafta içi)": (de["public"] == 1) & (de["bayram"] == 0) & workday,
        "Bayram öncesi/sonrası 3 gün (tatil değil, hafta içi)": (de["window"] == 1) & (de["offday"] == 0) & workday,
        "Ramazan (normal hafta içi)": (de["ramadan"] == 1) & (de["type"] == "Hafta içi"),
    }
    e = df.loc[EDA_YEARS]
    norm_wk = d["type"].reindex(e.index.normalize()).eq("Hafta içi").to_numpy()
    winter = e.index.month.isin([12, 1, 2]) & norm_wk
    summer = e.index.month.isin([6, 7, 8]) & norm_wk
    peak = lambda m: int(e.loc[m, "load"].groupby(e.index[m].hour).mean().idxmax())
    s = {
        "period_eda": "2016–2018 (eğitim + doğrulama)",
        "annual_twh": (df["load"].groupby(df.index.year).sum() / 1e6).round(1).to_dict(),
        "hourly_load_mwh_2016_2018": {k: round(float(v), 0) for k, v in
                                      e["load"].describe()[["min", "mean", "max"]].items()},
        "min_hour": str(e["load"].idxmin()), "max_hour": str(e["load"].idxmax()),
        "daily_energy_vs_normal_weekday_pct": {
            "Cumartesi": round(float(de.loc[de["type"] == "Cumartesi", "gwh"].mean() / wk * 100), 1),
            "Pazar": round(float(de.loc[de["type"] == "Pazar", "gwh"].mean() / wk * 100), 1),
        },
        "same_weekday_ratio_pct": {k: {"n_days": int(m.sum()), "mean_pct": round(float(re_[m].mean() * 100), 1),
                                       "min_pct": round(float(re_[m].min() * 100), 1)} for k, m in cls.items()},
        "peak_hour_weekday": {"kış (Ara–Şub)": peak(winter), "yaz (Haz–Ağu)": peak(summer)},
        "acf": ac,
        "bayram_2018_naive168": bay,
        "covid_apr_may_2020_vs_2019_pct": round(float(
            df.loc["2020-04":"2020-05", "load"].sum() / df.loc["2019-04":"2019-05", "load"].sum() * 100 - 100), 1),
    }
    return s


def to_markdown(s: dict) -> str:
    r = s["same_weekday_ratio_pct"]
    lines = [
        "# EDA özeti", "",
        f"Dönem: {s['period_eda']}. Figürler `results/figures/0*.png`.", "",
        f"- Yıllık tüketim (TWh): {s['annual_twh']}",
        f"- Saatlik yük (MWh, 2016–2018): min {tr_num(s['hourly_load_mwh_2016_2018']['min'], 0)} ({s['min_hour']}), "
        f"ort. {tr_num(s['hourly_load_mwh_2016_2018']['mean'], 0)}, maks {tr_num(s['hourly_load_mwh_2016_2018']['max'], 0)} ({s['max_hour']})",
        f"- Normal hafta içine göre günlük enerji: Cumartesi %{tr_num(s['daily_energy_vs_normal_weekday_pct']['Cumartesi'])}, "
        f"Pazar %{tr_num(s['daily_energy_vs_normal_weekday_pct']['Pazar'])}",
        f"- Hafta içi pik saati: kış {s['peak_hour_weekday']['kış (Ara–Şub)']:02d}:00, yaz {s['peak_hour_weekday']['yaz (Haz–Ağu)']:02d}:00",
        f"- Otokorelasyon: " + ", ".join(f"{k.split('_')[1]} sa {tr_num(v, 3)}" for k, v in s["acf"].items()),
        f"- COVID: Nisan–Mayıs 2020 tüketimi 2019'un aynı dönemine göre %{tr_num(s['covid_apr_may_2020_vs_2019_pct'])}",
        "", "## Tatil etkisi (günlük enerji / aynı hafta gününün komşu normal günleri)", "",
        "| Gün sınıfı | Gün | Ortalama | En düşük |", "|---|---|---|---|",
    ] + [f"| {k} | {v['n_days']} | %{tr_num(v['mean_pct'])} | %{tr_num(v['min_pct'])} |" for k, v in r.items()] + [
        "", "## Naive-168 bayramda (Kurban 2018)", "",
        f"- MAPE: önceki normal hafta %{tr_num(s['bayram_2018_naive168']['naive168_mape_normal_week_before_pct'])}, "
        f"bayram haftası %{tr_num(s['bayram_2018_naive168']['naive168_mape_bayram_week_pct'])}, "
        f"sonraki hafta %{tr_num(s['bayram_2018_naive168']['naive168_mape_week_after_pct'])}",
    ]
    return "\n".join(lines) + "\n"


def run(df: pd.DataFrame | None = None) -> dict:
    df = F.build_feature_table() if df is None else df
    d = daily_table(df)
    paths = [fig_overview(df), fig_profiles(df, d), fig_heatmap(df)]
    p, bay = fig_bayram(df)
    paths.append(p)
    p, ac = fig_acf(df)
    paths.append(p)
    s = summarize(df, d, bay, ac)
    s["figures"] = [str(x.relative_to(ROOT)) for x in paths]
    out = ROOT / "results"
    (out / "eda_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "eda_summary.md").write_text(to_markdown(s), encoding="utf-8")
    return s


if __name__ == "__main__":
    print(to_markdown(run()))
