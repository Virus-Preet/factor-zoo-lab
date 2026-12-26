"""Unit tests for the statistics, plus one end-to-end replication check."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from src import stats as st

ROOT = Path(__file__).resolve().parent.parent


def test_tstat_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.normal(0.005, 0.03, 300)
    assert st.tstat(x) == pytest.approx(sps.ttest_1samp(x, 0).statistic, rel=1e-10)


def test_tstat_ignores_nan():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    assert st.tstat(x) == pytest.approx(st.tstat(np.array([1.0, 2.0, 3.0, 4.0])))


def test_newey_west_shrinks_t_under_positive_autocorrelation():
    rng = np.random.default_rng(1)
    e = rng.normal(size=600)
    x = np.zeros(600)
    for i in range(1, 600):
        x[i] = 0.9 * x[i - 1] + e[i]
    x = x + 0.05
    assert abs(st.newey_west_tstat(x)) < abs(st.tstat(x))


def test_bh_matches_step_up_definition():
    p = np.array([0.001, 0.02, 0.03, 0.5, 0.9])
    m = p.size
    expected = [min(min(m * p[j] / (j + 1) for j in range(i, m)), 1.0) for i in range(m)]
    assert st.benjamini_hochberg(p) == pytest.approx(expected)


def test_by_is_bh_times_harmonic_number():
    p = np.array([0.001, 0.02, 0.03, 0.5, 0.9])
    c_m = np.sum(1.0 / np.arange(1, p.size + 1))
    assert st.benjamini_yekutieli(p) == pytest.approx(np.minimum(st.benjamini_hochberg(p) * c_m, 1.0))


def test_holm_step_down():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    m = p.size
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    expected = np.empty(m)
    expected[order] = np.minimum(adj, 1.0)
    assert st.holm(p) == pytest.approx(expected)


def test_bonferroni():
    assert st.bonferroni(np.array([0.001, 0.5])) == pytest.approx([0.002, 1.0])


@pytest.mark.parametrize("adjust", [st.benjamini_hochberg, st.benjamini_yekutieli, st.holm, st.bonferroni])
def test_adjustments_are_bounded_and_order_preserving(adjust):
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 200)
    a = adjust(p)
    assert np.all((a >= 0) & (a <= 1))
    assert np.all(np.diff(a[np.argsort(p)]) >= -1e-12)


def test_bootstrap_recovers_observed_t_and_finds_a_real_signal():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.03, size=(240, 6))
    X[:, 0] += 0.01
    res = st.bootstrap_max_t(X, B=200, seed=1)
    expected = np.array([st.tstat(X[:, j]) for j in range(X.shape[1])])
    assert res["t_obs"] == pytest.approx(expected, rel=1e-6)
    assert res["p_boot"][0] < 0.05
    assert res["p_max"] < 0.05
    assert 1.5 < res["threshold_95"] < 6.0


def test_bootstrap_threshold_grows_with_the_number_of_predictors():
    rng = np.random.default_rng(4)
    few = st.bootstrap_max_t(rng.normal(0, 0.03, size=(360, 5)), B=400, seed=5)["threshold_95"]
    many = st.bootstrap_max_t(rng.normal(0, 0.03, size=(360, 200)), B=400, seed=5)["threshold_95"]
    assert many > few


def test_bootstrap_handles_ragged_histories():
    rng = np.random.default_rng(6)
    X = rng.normal(0, 0.03, size=(200, 4))
    X[:50, 0] = np.nan
    res = st.bootstrap_max_t(X, B=200, seed=2)
    assert res["t_obs"][0] == pytest.approx(st.tstat(X[50:, 0]), rel=1e-6)
    assert np.all(np.isfinite(res["max_null"]))


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "PredictorLSretWide.parquet").exists(),
                    reason="run python src/fetch_data.py first")
def test_pipeline_replicates_the_official_in_sample_tstats():
    from src import analysis

    panel, sigdoc, official = analysis.load_inputs()
    assert panel.min().min() > -1.0, "panel must be in decimals"
    table, summary = analysis.build(panel, sigdoc, official, B=200, seed=1)

    assert summary["dataset"]["n_predictors"] == 212
    assert summary["replication_insample"]["n_within_official_rounding"] == 212
    assert summary["replication_insample"]["max_abs_diff"] < 0.0051
    assert table["ins_absdiff"].max() < 0.0051
