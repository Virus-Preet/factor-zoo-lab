"""Multiple-testing corrections and the joint bootstrap null for the factor zoo."""
from __future__ import annotations

import numpy as np
from scipy import stats as scipy_stats


def tstat(x: np.ndarray) -> float:
    """One-sample t-statistic of the mean (NaN-ignoring)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < 3:
        return float("nan")
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(n)))


def newey_west_tstat(x: np.ndarray, lags: int = 6) -> float:
    """t-statistic with a Bartlett-kernel (Newey-West) long-run variance."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n < lags + 3:
        return float("nan")
    e = x - x.mean()
    var = float(e @ e)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        var += 2.0 * w * float(e[lag:] @ e[:-lag])
    return float(x.mean() / np.sqrt(var / n**2))


def pvalues_two_sided(t, df) -> np.ndarray:
    return 2.0 * scipy_stats.t.sf(np.abs(np.asarray(t, float)), np.asarray(df, float))


def benjamini_hochberg(p) -> np.ndarray:
    """BH (1995) adjusted p-values (q-values), step-up with monotonicity."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def benjamini_yekutieli(p) -> np.ndarray:
    """BY (2001) adjusted p-values: BH q-values times the harmonic number c(m)."""
    p = np.asarray(p, dtype=float)
    m = p.size
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    return np.minimum(benjamini_hochberg(p) * c_m, 1.0)


def holm(p) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    adj = p[order] * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bonferroni(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.minimum(p * p.size, 1.0)


def _draw_index(rng: np.random.Generator, n: int, block: int) -> np.ndarray:
    if block <= 1:
        return rng.integers(0, n, size=n)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:n]


def bootstrap_max_t(X, B: int = 2000, seed: int = 7, block: int = 1, min_obs: int = 24) -> dict:
    """Joint bootstrap under the null that every predictor has zero mean.

    X : (T, M) monthly long-short returns, NaNs allowed (ragged histories).

    Every column is demeaned (so the null is literally true), then whole months
    are resampled *jointly* across columns, which keeps the cross-sectional
    correlation between predictors -- the reason a single-factor p-value is
    not a valid test in a zoo.

    block=1 is the i.i.d. month bootstrap; block>1 is a moving-block bootstrap
    that also preserves serial dependence.

    Returns
    -------
    t_obs    : (M,)   observed t-statistics
    max_null : (B,)   max_j t*_j in each bootstrap replication
    p_boot   : (M,)   per-predictor bootstrap p-value
    p_max    : float  bootstrap p-value of the observed maximum t-statistic
    """
    X = np.asarray(X, dtype=float)
    T, M = X.shape
    obs_mask = ~np.isnan(X)
    cnt0 = obs_mask.sum(axis=0)
    mu0 = np.nansum(X, axis=0) / np.maximum(cnt0, 1)
    sd0 = np.sqrt(np.nansum((X - mu0) ** 2, axis=0) / np.maximum(cnt0 - 1, 1))
    t_obs = mu0 / (sd0 / np.sqrt(np.maximum(cnt0, 1)))

    Z = np.where(obs_mask, X - mu0, 0.0).astype(np.float32)
    mask = obs_mask.astype(np.float32)

    rng = np.random.default_rng(seed)
    max_null = np.empty(B)
    exceed = np.zeros(M, dtype=np.int64)
    for b in range(B):
        idx = _draw_index(rng, T, block)
        zb = Z[idx]
        mb = mask[idx]
        cnt = mb.sum(axis=0)
        s = zb.sum(axis=0)
        ss = (zb * zb).sum(axis=0)
        var = (ss - s * s / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1)
        ok = (cnt >= min_obs) & (var > 0)
        tb = np.where(ok, s / np.sqrt(np.maximum(cnt, 1) * np.maximum(var, 1e-12)), 0.0)
        max_null[b] = tb.max()
        exceed += (np.abs(tb) >= np.abs(t_obs))
    p_boot = (1.0 + exceed) / (B + 1.0)
    p_max = float((1.0 + (max_null >= t_obs.max()).sum()) / (B + 1.0))
    return {
        "t_obs": t_obs,
        "max_null": max_null,
        "p_boot": p_boot,
        "p_max": p_max,
        "threshold_95": float(np.quantile(max_null, 0.95)),
    }
