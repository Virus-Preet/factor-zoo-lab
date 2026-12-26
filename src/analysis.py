"""Build the factor-zoo survival table and summary statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as st

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

ALPHA = 0.05
HLZ_HURDLE = 3.0
BOOT_B = 5000
BOOT_SEED = 20261226
BOOT_BLOCK = 12
MIN_POST_MONTHS = 60
OFFICIAL_ROUNDING = 0.0050001  # official tstats are stored to 2 decimals


def load_inputs():
    panel = pd.read_parquet(RAW / "PredictorLSretWide.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index("date").sort_index()
    # The published file stores monthly returns in percent (e.g. AM rbar = 0.63,
    # vol = 3.28); everything downstream works in decimals.
    panel = panel / 100.0
    if panel.min().min() <= -1.0:
        raise ValueError("monthly returns must be decimals: found a value below -100%")

    sigdoc = pd.read_csv(RAW / "SignalDoc.csv").set_index("Acronym")
    official = pd.read_excel(RAW / "PredictorSummary.xlsx", sheet_name="short").set_index("signalname")
    return panel, sigdoc, official


def build(panel: pd.DataFrame, sigdoc: pd.DataFrame, official: pd.DataFrame,
          B: int = BOOT_B, seed: int = BOOT_SEED, block: int = BOOT_BLOCK):
    cols = list(panel.columns)
    m = len(cols)

    full_t = np.empty(m)
    full_p = np.empty(m)
    full_n = np.empty(m, dtype=int)
    full_mean = np.empty(m)
    full_vol = np.empty(m)
    full_sharpe = np.empty(m)
    nw_t = np.empty(m)
    first = []
    last = []

    ins_n = np.empty(m, dtype=int)
    ins_t = np.empty(m)
    ins_mean = np.empty(m)
    ins_official = np.empty(m)
    post_n = np.empty(m, dtype=int)
    post_t = np.empty(m)
    post_mean = np.empty(m)
    post_sharpe = np.empty(m)

    for j, c in enumerate(cols):
        x = panel[c].dropna()
        n = x.size
        mu = x.mean()
        sd = x.std(ddof=1)
        full_n[j] = n
        full_mean[j] = mu
        full_vol[j] = sd
        full_sharpe[j] = mu / sd * np.sqrt(12.0)
        full_t[j] = mu / (sd / np.sqrt(n))
        nw_t[j] = st.newey_west_tstat(x.to_numpy(), lags=6)
        first.append(x.index.min())
        last.append(x.index.max())
        full_p[j] = st.pvalues_two_sided(full_t[j], n - 1)

        meta = sigdoc.loc[c]
        sy, ey = int(meta["SampleStartYear"]), int(meta["SampleEndYear"])
        ins = panel.loc[str(sy):str(ey), c].dropna()
        ins_n[j] = ins.size
        ins_t[j] = st.tstat(ins.to_numpy())
        ins_mean[j] = ins.mean()
        ins_official[j] = float(official.loc[c, "tstat"])
        post = panel.loc[panel.index.year > ey, c].dropna()
        post_n[j] = post.size
        post_mean[j] = post.mean() if post.size else np.nan
        post_t[j] = st.tstat(post.to_numpy())
        post_sharpe[j] = post.mean() / post.std(ddof=1) * np.sqrt(12.0) if post.size > 2 else np.nan

    out = pd.DataFrame(index=pd.Index(cols, name="signalname"))
    out["description"] = sigdoc.loc[cols, "LongDescription"].astype(str).values
    out["authors"] = sigdoc.loc[cols, "Authors"].astype(str).values
    out["year"] = sigdoc.loc[cols, "Year"].astype(int).values
    out["journal"] = sigdoc.loc[cols, "Journal"].astype(str).values
    out["cat_economic"] = sigdoc.loc[cols, "Cat.Economic"].astype(str).values
    out["predictability_op"] = sigdoc.loc[cols, "Predictability in OP"].astype(str).values

    out["n_months"] = full_n
    out["first_month"] = first
    out["last_month"] = last
    out["mean_pct"] = full_mean * 100.0
    out["vol_pct"] = full_vol * 100.0
    out["sharpe"] = full_sharpe
    out["tstat"] = full_t
    out["nw_tstat"] = nw_t
    out["p"] = full_p

    out["ins_n"] = ins_n
    out["ins_tstat"] = ins_t
    out["ins_tstat_official"] = ins_official
    out["ins_absdiff"] = np.abs(ins_t - ins_official)
    out["ins_mean_pct"] = ins_mean * 100.0

    out["post_n"] = post_n
    out["post_mean_pct"] = post_mean * 100.0
    out["post_tstat"] = post_t
    out["post_sharpe"] = post_sharpe
    decay = np.where((post_n >= MIN_POST_MONTHS) & (ins_mean > 0), post_mean / ins_mean, np.nan)
    out["decay_ratio"] = decay

    # ---- multiple-testing corrections (full sample) -------------------------
    q_bh = st.benjamini_hochberg(full_p)
    q_by = st.benjamini_yekutieli(full_p)
    p_holm = st.holm(full_p)
    p_bonf = st.bonferroni(full_p)
    out["q_bh"] = q_bh
    out["q_by"] = q_by
    out["p_holm"] = p_holm
    out["p_bonf"] = p_bonf

    out["pass_nominal"] = full_p <= ALPHA
    out["pass_hlz3"] = np.abs(full_t) >= HLZ_HURDLE
    out["pass_bh"] = q_bh <= ALPHA
    out["pass_by"] = q_by <= ALPHA
    out["pass_holm"] = p_holm <= ALPHA
    out["pass_bonf"] = p_bonf <= ALPHA

    # ---- joint bootstrap null ------------------------------------------------
    X = panel[cols].to_numpy(dtype=float)
    boot_iid = st.bootstrap_max_t(X, B=B, seed=seed, block=1)
    boot_blk = st.bootstrap_max_t(X, B=B, seed=seed, block=block)
    assert np.allclose(boot_iid["t_obs"], full_t, atol=1e-8)

    out["p_boot"] = boot_iid["p_boot"]
    out["pass_boot"] = np.abs(full_t) >= boot_iid["threshold_95"]
    out["pass_boot_block"] = np.abs(full_t) >= boot_blk["threshold_95"]

    out = out.sort_values("tstat", ascending=False)

    summary = {
        "dataset": {
            "n_predictors": int(m),
            "n_months": int(panel.shape[0]),
            "first_month": str(panel.index.min().date()),
            "last_month": str(panel.index.max().date()),
        },
        "full_sample": {
            "median_t": round(float(np.median(full_t)), 3),
            "median_abs_t": round(float(np.median(np.abs(full_t))), 3),
            "n_abs_t_ge_1_96": int((np.abs(full_t) >= 1.96).sum()),
            "n_abs_t_ge_3_0": int((np.abs(full_t) >= 3.0).sum()),
            "n_negative_mean": int((full_t < 0).sum()),
            "n_abs_t_ge_1_96_nw": int((np.abs(nw_t) >= 1.96).sum()),
        },
        "replication_insample": {
            "n": int(m),
            "n_within_official_rounding": int((out["ins_absdiff"] <= OFFICIAL_ROUNDING).sum()),
            "max_abs_diff": round(float(out["ins_absdiff"].max()), 6),
        },
        "multiple_testing": {
            "alpha": ALPHA,
            "hlz_t_gt_3_0": int(out["pass_hlz3"].sum()),
            "bonferroni": int(out["pass_bonf"].sum()),
            "holm": int(out["pass_holm"].sum()),
            "bh": int(out["pass_bh"].sum()),
            "by": int(out["pass_by"].sum()),
            "by_min_abs_t": round(float(out.loc[out["pass_by"], "tstat"].abs().min()), 3),
            "bh_min_abs_t": round(float(out.loc[out["pass_bh"], "tstat"].abs().min()), 3),
            "bonf_min_abs_t": round(float(out.loc[out["pass_bonf"], "tstat"].abs().min()), 3),
        },
        "bootstrap": {
            "B": B,
            "seed": seed,            "iid": {
                "threshold_95": round(boot_iid["threshold_95"], 3),
                "n_pass": int(out["pass_boot"].sum()),
                "p_max": boot_iid["p_max"],
            },
            "block": {
                "block": block,
                "threshold_95": round(boot_blk["threshold_95"], 3),
                "n_pass": int(out["pass_boot_block"].sum()),
                "p_max": boot_blk["p_max"],
            },
        },
        "dependence": _dependence(panel),
        "post_publication": {
            "n_with_post_sample": int((out["post_n"] >= MIN_POST_MONTHS).sum()),
            "min_post_months": MIN_POST_MONTHS,
            "median_decay_ratio": round(float(np.nanmedian(out["decay_ratio"])), 3),
            "mean_decay_ratio": round(float(np.nanmean(out["decay_ratio"])), 3),
            "frac_decay_negative": round(float((out["decay_ratio"].dropna() < 0).mean()), 3),
            "mean_ins_bp": round(float(ins_mean[post_n >= MIN_POST_MONTHS].mean() * 1e4), 1),
            "mean_post_bp": round(float(np.nanmean(post_mean[post_n >= MIN_POST_MONTHS]) * 1e4), 1),
            "median_ins_t": round(float(np.nanmedian(out.loc[out["post_n"] >= MIN_POST_MONTHS, "ins_tstat"])), 2),
            "median_post_t": round(float(np.nanmedian(out.loc[out["post_n"] >= MIN_POST_MONTHS, "post_tstat"])), 2),
            "frac_ins_sig_survive_post": _frac_ins_sig_survive(out),
        },
    }
    return out, summary


def _frac_ins_sig_survive(out: pd.DataFrame) -> float:
    """Share of in-sample significant (|t|>=1.96) predictors still |t|>=1.96 post-sample."""
    d = out[out["post_n"] >= MIN_POST_MONTHS]
    sig = d[np.abs(d["ins_tstat_official"]) >= 1.96]
    return round(float((np.abs(sig["post_tstat"]) >= 1.96).mean()), 3)


def _dependence(panel: pd.DataFrame, months: int = 300) -> dict:
    """How independent are the predictors? Mean pairwise correlation over all
    overlapping pairs, plus the participation-ratio effective count of
    independent bets on the balanced panel of the last `months` months."""
    C = panel.corr(min_periods=60).to_numpy()
    pairs = C[np.triu_indices_from(C, k=1)]
    pairs = pairs[np.isfinite(pairs)]

    recent = panel.tail(months).dropna(axis=1)
    Cr = recent.corr().to_numpy()
    recent_pairs = Cr[np.triu_indices_from(Cr, k=1)]
    lam = np.linalg.eigvalsh(Cr)
    lam = lam[lam > 0]
    return {
        "mean_pairwise_corr_all": round(float(pairs.mean()), 3),
        "n_pairs_all": int(pairs.size),
        "balanced_months": int(recent.shape[0]),
        "balanced_predictors": int(recent.shape[1]),
        "mean_pairwise_corr_balanced": round(float(recent_pairs.mean()), 3),
        "effective_independent_balanced": round(float(lam.sum() ** 2 / (lam**2).sum()), 1),
    }


def write(out: pd.DataFrame, summary: dict):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "factor_stats.csv", float_format="%.6g")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return RESULTS


if __name__ == "__main__":
    panel, sigdoc, official = load_inputs()
    table, summary = build(panel, sigdoc, official)
    write(table, summary)
    print(json.dumps(summary, indent=2))
