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


def test_newey_west_matches_a_hand_computed_long_run_variance():
    """x = 1..4, lags = 1. e = x - 2.5 = (-1.5, -0.5, 0.5, 1.5), so e'e = 5.00 and
    e[1:]'e[:-1] = 0.75 - 0.25 + 0.75 = 1.25. The Bartlett weight is 1 - 1/2 = 0.5, so
    the long-run variance is 5.00 + 2 * 0.5 * 1.25 = 6.25 and t = 2.5 / sqrt(6.25/16) = 4.
    A flat weight (Newey-West without the kernel) would give t = 3.651 instead."""
    assert st.newey_west_tstat(np.array([1.0, 2.0, 3.0, 4.0]), lags=1) == pytest.approx(4.0)


def test_newey_west_needs_three_more_observations_than_its_lags():
    """Below `lags + 3` the estimator returns NaN instead of a number built from too
    few autocovariances."""
    assert np.isnan(st.newey_west_tstat(np.array([1.0, 2.0, 3.0]), lags=1))
    assert np.isnan(st.newey_west_tstat(np.arange(6.0), lags=4))
    assert np.isfinite(st.newey_west_tstat(np.arange(5.0), lags=2))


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


# The checks above compare each correction with a restatement of its own definition,
# so a misread definition would pass them. P_FIXTURE is worked out on paper instead:
# sorted p = 0.008, 0.01, 0.03, 0.04, 0.5 at m = 5, harmonic number H_5 = 137/60.
#   BH   min_{j>=i} 5*p_(j)/j over {0.04, 0.025, 0.05, 0.05, 0.5}  -> 0.025, 0.025, 0.05, 0.05, 0.5
#   BY   BH * 137/60                                             -> 0.0570833, 0.0570833, 0.1141667, 0.1141667, 1.0
#   Holm cummax of (5,4,3,2,1) * p_(i) over {0.04,0.04,0.09,0.08,0.5} -> 0.04, 0.04, 0.09, 0.09, 0.5
#   Bonf 5 * p capped at 1                                      -> 0.05, 0.2, 0.15, 0.04, 1.0
P_FIXTURE = np.array([0.01, 0.04, 0.03, 0.008, 0.5])
BH_HAND = [0.025, 0.05, 0.05, 0.025, 0.5]
HOLM_HAND = [0.04, 0.09, 0.09, 0.04, 0.5]
BONF_HAND = [0.05, 0.2, 0.15, 0.04, 1.0]
BY_HAND = [0.057083333, 0.114166667, 0.114166667, 0.057083333, 1.0]


def test_bh_hand_computed_values():
    assert st.benjamini_hochberg(P_FIXTURE) == pytest.approx(BH_HAND)


def test_by_hand_computed_values():
    assert st.benjamini_yekutieli(P_FIXTURE) == pytest.approx(BY_HAND)


def test_holm_hand_computed_values():
    assert st.holm(P_FIXTURE) == pytest.approx(HOLM_HAND)


def test_bonferroni_hand_computed_values():
    assert st.bonferroni(P_FIXTURE) == pytest.approx(BONF_HAND)


def test_survivor_counts_on_the_hand_computed_fixture():
    """The Headline table's ordering, on numbers nobody derived from the code."""
    counts = {
        "nominal": int((P_FIXTURE <= 0.05).sum()),
        "bh": int((st.benjamini_hochberg(P_FIXTURE) <= 0.05).sum()),
        "by": int((st.benjamini_yekutieli(P_FIXTURE) <= 0.05).sum()),
        "holm": int((st.holm(P_FIXTURE) <= 0.05).sum()),
        "bonferroni": int((st.bonferroni(P_FIXTURE) <= 0.05).sum()),
    }
    assert counts == {"nominal": 4, "bh": 4, "by": 0, "holm": 2, "bonferroni": 2}


def test_adjusted_p_values_land_exactly_on_the_alpha_boundary():
    """`<=` versus `<` is a one-survivor difference on this fixture.

    Two paths reach 0.05 exactly (5*0.04/4 and 5*0.01), while the third nominal
    0.05 neighbour computes one ulp low at 0.049999999999999996, so a strict
    inequality drops the exact hits and keeps the near miss.
    """
    bh = st.benjamini_hochberg(P_FIXTURE)
    bonf = st.bonferroni(P_FIXTURE)
    assert (bh == 0.05).sum() == 1 and (bonf == 0.05).sum() == 1
    assert int((bh < 0.05).sum()) == int((bh <= 0.05).sum()) - 1
    assert int((bonf < 0.05).sum()) == int((bonf <= 0.05).sum()) - 1


def test_bh_and_holm_give_tied_p_values_the_same_adjustment():
    p = np.array([0.02, 0.6, 0.02])
    bh = st.benjamini_hochberg(p)
    holm = st.holm(p)
    assert bh[0] == bh[2] and holm[0] == holm[2]
    assert bh[0] == pytest.approx(3 * 0.02 / 2)          # step-up picks rank 2
    assert holm[0] == pytest.approx(max(3 * 0.02, 2 * 0.02))  # step-down picks rank 1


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


def test_moving_block_draws_are_contiguous_runs_inside_the_sample():
    """`block > 1` is what makes the robustness check in the README mean anything, and
    `bootstrap_max_t` cannot distinguish a block draw from an i.i.d. one on its own."""
    n, block = 100, 12
    idx = st._draw_index(np.random.default_rng(1), n, block)
    assert idx.size == n
    assert idx.min() >= 0 and idx.max() <= n - 1
    steps = np.diff(idx)
    breaks = int((steps != 1).sum())
    assert 0 < breaks <= int(np.ceil(n / block))            # one break per block join
    assert (steps[steps == 1].size / (n - 1)) > 0.8         # mostly contiguous
    iid = st._draw_index(np.random.default_rng(1), n, 1)
    assert np.all(np.diff(iid) != 1) and len(set(iid.tolist())) < n


def test_block_bootstrap_raises_the_hurdle_only_when_months_are_dependent():
    """The documented mechanism: resampling whole blocks keeps autocorrelation in the
    null, so a serially dependent panel gets a higher hurdle than an i.i.d. draw, while
    an independent panel gets almost the same one from either."""
    rng = np.random.default_rng(4)

    def ar1_panel(rho: float) -> np.ndarray:
        e = rng.normal(0.0, 1.0, size=(480, 6))
        x = np.empty_like(e)
        x[0] = e[0]
        for i in range(1, e.shape[0]):
            x[i] = rho * x[i - 1] + e[i]
        return x + 0.02

    dependent = ar1_panel(0.7)
    iid = st.bootstrap_max_t(dependent, B=1500, seed=3, block=1)["threshold_95"]
    blk = st.bootstrap_max_t(dependent, B=1500, seed=3, block=12)["threshold_95"]
    assert blk > iid * 1.5

    independent = rng.normal(0.02, 1.0, size=(480, 6))
    iid0 = st.bootstrap_max_t(independent, B=1500, seed=3, block=1)["threshold_95"]
    blk0 = st.bootstrap_max_t(independent, B=1500, seed=3, block=12)["threshold_95"]
    assert abs(blk0 - iid0) < 0.5 * iid0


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
