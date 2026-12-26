"""Figures for the factor-zoo replication lab."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

HORIZON = 240  # months since inception shown on the ordered surface

NAVY = "#1f3b73"
TEAL = "#2a9d8f"
ORANGE = "#e76f51"
GREY = "#98a2b3"
GOLD = "#e9b44c"

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})


def _cumulative_grid(panel: pd.DataFrame, table: pd.DataFrame, horizon: int = HORIZON):
    """Cumulative log-return (%) over the first `horizon` months of each predictor,
    columns ordered by full-sample t-statistic (descending)."""
    names = [c for c in table.index if table.loc[c, "n_months"] >= horizon]
    Z = np.empty((horizon, len(names)))
    for j, c in enumerate(names):
        r = panel[c].dropna().to_numpy()[:horizon]
        Z[:, j] = np.cumsum(np.log1p(r)) * 100.0
    return names, Z


def ordered_surface_3d(panel, table, horizon: int = HORIZON, path: Path | None = None):
    path = path or FIGURES / "fig1_ordered_surface_3d.png"
    names, Z = _cumulative_grid(panel, table, horizon)
    lo, hi = np.percentile(Z, [2, 98])
    X, Y = np.meshgrid(np.arange(len(names)), np.arange(horizon))
    fig = plt.figure(figsize=(10, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, np.clip(Z, lo, hi), cmap="viridis", rstride=2, cstride=1,
                           linewidth=0, antialiased=True, vmin=lo, vmax=hi)
    ax.set_zlim(lo, hi)
    ax.view_init(elev=24, azim=-70)
    ax.set_xlabel("\npredictor rank (by full-sample t-stat)", labelpad=6)
    ax.set_ylabel("\nmonths since inception", labelpad=6)
    ax.set_zlabel("cumulative log return (%)", labelpad=6)
    ax.set_title(f"The factor zoo, ordered: {len(names)} long-short predictors, "
                 f"first {horizon // 12} years of each\n"
                 f"(height clipped at the 2nd/98th percentile, {lo:.0f}% to {hi:.0f}%)", pad=10)
    cb = fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.06)
    cb.set_label("cumulative log return (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def ordered_surface_heatmap(panel, table, horizon: int = HORIZON, path: Path | None = None):
    path = path or FIGURES / "fig2_ordered_surface_heatmap.png"
    names, Z = _cumulative_grid(panel, table, horizon)
    lo, hi = np.percentile(Z, [2, 98])
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    im = ax.imshow(Z, aspect="auto", origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                   extent=[0, len(names), 0, horizon / 12])
    ax.set_xlabel("predictor rank (by full-sample t-stat)")
    ax.set_ylabel("years since inception")
    ax.set_title(f"Cumulative log return of the ordered zoo ({len(names)} predictors, "
                 f"colour clipped at the 2nd/98th percentile)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.set_label("cumulative log return (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def tstat_thresholds(table: pd.DataFrame, summary: dict, path: Path | None = None):
    path = path or FIGURES / "fig3_tstat_thresholds.png"
    t = table["tstat"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.arange(np.floor(t.min()), np.ceil(t.max()) + 0.5, 0.5)
    ax.hist(t, bins=bins, color=GREY, edgecolor="white", linewidth=0.4)
    survive = table.loc[table["pass_by"], "tstat"]
    ax.hist(survive, bins=bins, color=NAVY, edgecolor="white", linewidth=0.4,
            label=f"survives Benjamini-Yekutieli 5% ({len(survive)})")
    lines = [
        (1.96, f"uncorrected |t|=1.96  ({(np.abs(t) >= 1.96).sum()})", GREY),
        (3.0, f"Harvey-Liu-Zhu |t|=3.0  ({(np.abs(t) >= 3.0).sum()})", ORANGE),
        (summary["bootstrap"]["iid"]["threshold_95"],
         f"bootstrap max-t 95%  ({summary['bootstrap']['iid']['n_pass']})", TEAL),
        (summary["multiple_testing"]["bonf_min_abs_t"],
         f"Bonferroni 5%  ({summary['multiple_testing']['bonferroni']})", GOLD),
    ]
    for x, label, color in lines:
        ax.axvline(x, color=color, linestyle="--", linewidth=1.4)
        ax.annotate(label, xy=(x, ax.get_ylim()[1]), xytext=(x + 0.15, ax.get_ylim()[1] * (0.98 - 0.11 * lines.index((x, label, color)))),
                    color=color, fontsize=8, va="top")
    ax.set_xlabel("full-sample t-statistic of the long-short portfolio (1926-2025)")
    ax.set_ylabel("number of predictors")
    ax.set_title(f"t-statistics of {len(t)} predictors against four hurdles")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def survival_counts(table: pd.DataFrame, summary: dict, path: Path | None = None):
    path = path or FIGURES / "fig4_survival_counts.png"
    m = len(table)
    boot = summary["bootstrap"]
    items = [
        ("Uncorrected |t|>1.96", int((table["p"] <= 0.05).sum()), GREY),
        ("Benjamini-Hochberg FDR 5%", summary["multiple_testing"]["bh"], NAVY),
        ("Benjamini-Yekutieli FDR 5%", summary["multiple_testing"]["by"], NAVY),
        ("Harvey-Liu-Zhu |t|>3.0", summary["multiple_testing"]["hlz_t_gt_3_0"], NAVY),
        ("Holm FWER 5%", summary["multiple_testing"]["holm"], NAVY),
        (f"Bootstrap max-t 95% (i.i.d. months, |t|>{boot['iid']['threshold_95']:.2f})",
         boot["iid"]["n_pass"], NAVY),
        ("Bonferroni FWER 5%", summary["multiple_testing"]["bonferroni"], NAVY),
        (f"Bootstrap max-t 95% (12-month blocks, |t|>{boot['block']['threshold_95']:.2f})",
         boot["block"]["n_pass"], NAVY),
    ]
    items.sort(key=lambda kv: kv[1])
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    colors = [i[2] for i in items]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v} / {m}  ({v / m:.0%})",
                va="center", fontsize=8)
    ax.set_xlim(0, m * 1.12)
    ax.set_xlabel("predictors that survive")
    ax.set_title("How many of the zoo's predictors survive each correction")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def survivor_paths(panel, table, horizon: int = HORIZON, path: Path | None = None):
    path = path or FIGURES / "fig5_survivor_paths.png"
    names, Z = _cumulative_grid(panel, table, horizon)
    keep = np.array([bool(table.loc[c, "pass_by"]) for c in names])
    x = np.arange(horizon) / 12.0
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for mask, label, color in ((keep, f"survives Benjamini-Yekutieli 5% (n={keep.sum()})", NAVY),
                               (~keep, f"does not survive (n={(~keep).sum()})", GREY)):
        group = Z[:, mask]
        mean = group.mean(axis=1)
        lo = np.percentile(group, 10, axis=1)
        hi = np.percentile(group, 90, axis=1)
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, label=label)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("years since inception")
    ax.set_ylabel("cumulative log return (%)")
    ax.set_title("Average path of the survivors versus the rest (10-90% band)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def post_publication_decay(table: pd.DataFrame, summary: dict, path: Path | None = None):
    path = path or FIGURES / "fig6_post_publication_decay.png"
    d = table[table["post_n"] >= summary["post_publication"]["min_post_months"]].copy()
    d = d[np.isfinite(d["decay_ratio"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

    ax = axes[0]
    ax.scatter(d["ins_mean_pct"], d["post_mean_pct"], s=16, color=NAVY, alpha=0.65, linewidth=0)
    lim = [min(d["ins_mean_pct"].min(), d["post_mean_pct"].min()) - 0.05,
           max(d["ins_mean_pct"].max(), d["post_mean_pct"].max()) + 0.05]
    ax.plot(lim, lim, color=ORANGE, linestyle="--", linewidth=1.2, label="no decay")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("in-sample mean monthly return (%)")
    ax.set_ylabel("post-sample mean monthly return (%)")
    ax.set_title("Published sample vs everything after it")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    ratio = d["decay_ratio"].to_numpy()
    ax.hist(np.clip(ratio, -1, 3), bins=30, color=GREY, edgecolor="white", linewidth=0.4)
    med = float(np.median(ratio))
    ax.axvline(med, color=NAVY, linestyle="--", linewidth=1.6)
    ax.annotate(f"median = {med:.2f}", xy=(med, ax.get_ylim()[1]), xytext=(med + 0.05, ax.get_ylim()[1] * 0.95),
                color=NAVY, fontsize=8, va="top")
    ax.axvline(1.0, color=ORANGE, linestyle="--", linewidth=1.2)
    ax.set_xlabel("post-sample / in-sample mean return (clipped to [-1, 3])")
    ax.set_ylabel("number of predictors")
    ax.set_title(f"Decay after the published sample ({len(d)} predictors)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(panel: pd.DataFrame, table: pd.DataFrame, summary: dict) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return [
        ordered_surface_3d(panel, table),
        ordered_surface_heatmap(panel, table),
        tstat_thresholds(table, summary),
        survival_counts(table, summary),
        survivor_paths(panel, table),
        post_publication_decay(table, summary),
    ]
