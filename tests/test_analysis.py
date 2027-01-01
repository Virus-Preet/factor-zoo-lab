"""The analysis layer: the survival table, its summary block, and the units in.

`src/analysis.py` turns a panel of monthly returns into `results/factor_stats.csv`
and `results/summary.json`, i.e. every number in the README. The only test that
reached it was `test_pipeline_replicates_the_official_in_sample_tstats`, which skips
while `data/raw/` is absent -- so on a fresh clone, and in the CI `tests` job, the
analysis layer was never executed at all. Everything here runs on a synthetic panel
or on the committed artefacts, so it runs everywhere.

The synthetic panel is built backwards from planted t-statistics: each column is
re-centred so its realised one-sample t equals the target exactly, which makes every
p-value a lookup (`2 * t.sf(|t|, n-1)`) and therefore every survivor flag something
you can work out on paper rather than read back out of the implementation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import analysis
from src import figures
from src import stats as st

ROOT = analysis.ROOT
ALPHA = analysis.ALPHA

NAMES = ["STRONG", "MID", "RAGGED", "SHORTPOST", "NEG", "BORDER", "WEAK", "NULLA", "NULLB"]
# Full-sample t-statistics the fixture forces, and the months each column has.
PLANTED_T = [13.0, 9.0, 6.0, 4.5, -3.5, 2.515, 2.35, 1.5, 0.6]
MONTHS = [400, 400, 220, 400, 400, 400, 400, 400, 400]
SD = 0.03
RHO = 0.5          # monthly autocorrelation, so the block bootstrap has work to do
# |official t| >= 1.96 is what `_frac_ins_sig_survive` treats as published-significant.
OFFICIAL_T = [2.10, 1.50, 2.40, 2.20, 2.05, 0.40, 0.90, 0.30, 2.10]

# Hand-derived from PLANTED_T at m = 9, alpha = 0.05, H_9 = 7129/2520 = 2.82897:
#   rank by p: STRONG, MID, RAGGED, SHORTPOST, NEG, BORDER, WEAK, NULLA, NULLB
#   p = 1.8e-32, 9.3e-18, 8.1e-9, 8.9e-6, 5.2e-4, 1.23e-2, 1.93e-2, 1.34e-1, 5.49e-1
#   BORDER (rank 6, p = 0.01230) is the discriminating one: BH 9p/6 = 0.0184 and
#   Holm 3p = 0.0492 pass, while BY 0.0184 * 2.82897 = 0.0522 and Bonferroni
#   9p = 0.1107 fail. WEAK (rank 7) adds the next cut down: Holm 3p = 0.0578 now
#   fails too. NEG reaches every correction through |t| = 3.5 despite its negative mean.
EXPECTED_PASS = pd.DataFrame(
    {
        "pass_nominal": [1, 1, 1, 1, 1, 1, 1, 0, 0],
        "pass_hlz3":    [1, 1, 1, 1, 1, 0, 0, 0, 0],
        "pass_bh":      [1, 1, 1, 1, 1, 1, 1, 0, 0],
        "pass_by":      [1, 1, 1, 1, 1, 0, 0, 0, 0],
        "pass_holm":    [1, 1, 1, 1, 1, 1, 0, 0, 0],
        "pass_bonf":    [1, 1, 1, 1, 1, 0, 0, 0, 0],
    },
    index=NAMES,
).astype(bool)
EXPECTED_COUNTS = {"nominal": 7, "hlz": 5, "bh": 7, "by": 5, "holm": 6, "bonf": 5}


def plant_t(rng, target: float, n: int, sd: float = SD, rho: float = RHO) -> np.ndarray:
    """An AR(1) draw of length `n` whose one-sample t-statistic is exactly `target`.

    Re-centring leaves the standard deviation alone, so t = mean / (sd / sqrt(n)) lands
    on the target while the months stay serially dependent.
    """
    e = rng.normal(0.0, sd, n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x - x.mean() + target * x.std(ddof=1) / np.sqrt(n)


def make_zoo(B: int = 400, seed: int = 7):
    """9 predictors x 400 months (1926-01 .. 1959-04) with a known design.

    RAGGED is NaN for its first 180 months, so it has 220 observations and is absent
    from the last-300-month balanced panel. SHORTPOST's published sample ends in the
    final year, so it has no post-sample at all. NEG has a negative in-sample mean.
    """
    rng = np.random.default_rng(20260101)
    dates = pd.date_range("1926-01-31", periods=400, freq="ME")
    panel = pd.DataFrame(index=dates)
    for name, t, n in zip(NAMES, PLANTED_T, MONTHS):
        if n == dates.size:
            panel[name] = plant_t(rng, t, n)
        else:
            panel[name] = np.concatenate([np.full(dates.size - n, np.nan), plant_t(rng, t, n)])

    sigdoc = pd.DataFrame({
        "LongDescription": [f"the {n.lower()} predictor" for n in NAMES],
        "Authors": ["Doe, J." for _ in NAMES],
        "Year": [1950 + i for i in range(len(NAMES))],
        "Journal": ["Journal of Synthetic Finance" for _ in NAMES],
        "Cat.Economic": ["category" for _ in NAMES],
        "Predictability in OP": ["y" for _ in NAMES],
        "SampleStartYear": [1926 for _ in NAMES],
        "SampleEndYear": [1959 if n == "SHORTPOST" else 1950 for n in NAMES],
    }, index=NAMES)
    official = pd.DataFrame({"tstat": OFFICIAL_T}, index=pd.Index(NAMES, name="signalname"))
    out, summary = analysis.build(panel, sigdoc, official, B=B, seed=seed, block=analysis.BOOT_BLOCK)
    return panel, sigdoc, official, out, summary


@pytest.fixture(scope="module")
def zoo():
    return make_zoo()


def write_raw(dir_, returns: dict[str, list[float]]):
    """A stand-in `data/raw/` in the published layout, with returns in percent."""
    names = list(returns)
    dates = pd.date_range("1950-01-31", periods=len(next(iter(returns.values()))), freq="ME")
    frame = pd.DataFrame(returns, index=dates)
    frame["date"] = dates
    frame.to_parquet(dir_ / "PredictorLSretWide.parquet", index=False)
    pd.DataFrame({
        "SampleStartYear": [1950] * len(names),
        "SampleEndYear": [1950] * len(names),
        "LongDescription": [f"the {n} predictor" for n in names],
        "Authors": ["Doe, J." for _ in names],
        "Year": [1950] * len(names),
        "Journal": ["J" for _ in names],
        "Cat.Economic": ["c" for _ in names],
        "Predictability in OP": ["y" for _ in names],
    }, index=pd.Index(names, name="Acronym")).to_csv(dir_ / "SignalDoc.csv")
    pd.DataFrame({"tstat": [1.23] * len(names)},
                 index=pd.Index(names, name="signalname")
                 ).to_excel(dir_ / "PredictorSummary.xlsx", sheet_name="short")
    return dir_


# ---- the table contract ----------------------------------------------------

def test_build_returns_every_published_column(zoo):
    *_, out, _ = zoo
    for column in ["tstat", "nw_tstat", "p", "sharpe", "ins_tstat", "ins_absdiff",
                   "post_tstat", "decay_ratio", "q_bh", "q_by", "p_holm", "p_bonf",
                   "pass_nominal", "pass_hlz3", "pass_bh", "pass_by", "pass_holm",
                   "pass_bonf", "p_boot", "pass_boot", "pass_boot_block"]:
        assert column in out.columns, column
    assert out.index.name == "signalname"
    assert set(out.index) == set(NAMES)


def test_table_is_sorted_by_full_sample_t_descending(zoo):
    *_, out, _ = zoo
    assert np.all(out["tstat"].to_numpy()[1:] <= out["tstat"].to_numpy()[:-1])


def test_planted_t_statistics_are_reproduced_exactly(zoo):
    """If this fails, the fixture stopped meaning what the expectations below assume."""
    *_, out, _ = zoo
    assert out.loc[NAMES, "tstat"].to_numpy() == pytest.approx(PLANTED_T, abs=1e-9)
    assert out.loc[NAMES, "n_months"].to_list() == MONTHS


def test_survivor_flags_match_the_hand_derived_profile(zoo):
    *_, out, _ = zoo
    got = out[EXPECTED_PASS.columns]
    assert got.equals(EXPECTED_PASS.loc[got.index])


def test_survivor_counts_match_the_hand_derived_numbers(zoo):
    *_, out, _ = zoo
    assert dict(nominal=int(out["pass_nominal"].sum()), hlz=int(out["pass_hlz3"].sum()),
                bh=int(out["pass_bh"].sum()), by=int(out["pass_by"].sum()),
                holm=int(out["pass_holm"].sum()), bonf=int(out["pass_bonf"].sum())
                ) == EXPECTED_COUNTS


def test_pass_flags_are_the_documented_comparisons(zoo):
    """A flag column and the threshold it claims must not drift apart in one file."""
    *_, out, _ = zoo
    assert (out["pass_nominal"] == (out["p"] <= ALPHA)).all()
    assert (out["pass_bh"] == (out["q_bh"] <= ALPHA)).all()
    assert (out["pass_by"] == (out["q_by"] <= ALPHA)).all()
    assert (out["pass_holm"] == (out["p_holm"] <= ALPHA)).all()
    assert (out["pass_bonf"] == (out["p_bonf"] <= ALPHA)).all()
    assert (out["pass_hlz3"] == (out["tstat"].abs() >= analysis.HLZ_HURDLE)).all()


def test_survivor_sets_nest_in_the_order_the_headline_table_claims(zoo):
    # Holm dominates Bonferroni and BY is BH scaled up, so those pairs nest by
    # construction. Neither FDR method can pass a predictor the raw p-value fails,
    # because q_i = m*p_j/j for some j >= i, and that one is a property of the
    # definitions rather than a restatement of the code.
    *_, out, _ = zoo
    for weaker, stronger in [("pass_bonf", "pass_holm"), ("pass_by", "pass_bh")]:
        assert int((out[weaker] & ~out[stronger]).sum()) == 0, (weaker, stronger)
    for survivor in ["pass_holm", "pass_bonf", "pass_bh", "pass_by"]:
        assert int((out[survivor] & ~out["pass_nominal"]).sum()) == 0, survivor


def test_hlz_hurdle_uses_absolute_t(zoo):
    """NEG is significantly *negative*: |t| = 3.5 passes the hurdle and the FWER tests."""
    *_, out, _ = zoo
    assert out.loc["NEG", "tstat"] == pytest.approx(-3.5)
    assert bool(out.loc["NEG", "pass_hlz3"]) and bool(out.loc["NEG", "pass_bonf"])
    assert not bool(out.loc["WEAK", "pass_hlz3"])


# ---- the summary block -----------------------------------------------------

def test_summary_counts_are_the_table_sums(zoo):
    *_, out, summary = zoo
    mt = summary["multiple_testing"]
    assert mt["alpha"] == ALPHA
    assert mt["hlz_t_gt_3_0"] == int(out["pass_hlz3"].sum()) == EXPECTED_COUNTS["hlz"]
    assert mt["bonferroni"] == int(out["pass_bonf"].sum()) == EXPECTED_COUNTS["bonf"]
    assert mt["holm"] == int(out["pass_holm"].sum()) == EXPECTED_COUNTS["holm"]
    assert mt["bh"] == int(out["pass_bh"].sum()) == EXPECTED_COUNTS["bh"]
    assert mt["by"] == int(out["pass_by"].sum()) == EXPECTED_COUNTS["by"]
    assert summary["dataset"]["n_predictors"] == len(NAMES)
    assert summary["dataset"]["n_months"] == 400
    assert summary["dataset"]["first_month"] == "1926-01-31"
    assert summary["dataset"]["last_month"] == "1959-04-30"


def test_summary_reports_the_weakest_survivor_not_the_strongest(zoo):
    *_, out, summary = zoo
    mt = summary["multiple_testing"]
    assert mt["bh_min_abs_t"] == pytest.approx(2.35, abs=5e-3)     # WEAK survives BH
    assert mt["by_min_abs_t"] == pytest.approx(3.5, abs=5e-3)      # NEG is the last BY one
    assert mt["bonf_min_abs_t"] == pytest.approx(3.5, abs=5e-3)
    for key, column in [("bh_min_abs_t", "pass_bh"), ("bonf_min_abs_t", "pass_bonf")]:
        assert mt[key] == pytest.approx(float(out.loc[out[column], "tstat"].abs().min()), abs=5e-4)
    assert mt["bh_min_abs_t"] <= mt["bonf_min_abs_t"]


def test_bootstrap_hurdle_and_its_pass_count_agree(zoo):
    *_, out, summary = zoo
    boot = summary["bootstrap"]
    assert (boot["B"], boot["seed"], boot["block"]["block"]) == (400, 7, analysis.BOOT_BLOCK)
    for key, column in [("iid", "pass_boot"), ("block", "pass_boot_block")]:
        section = boot[key]
        assert section["n_pass"] == int(out[column].sum())
        assert 0.0 < section["p_max"] <= 1.0
        assert (out.loc[out[column], "tstat"].abs() >= section["threshold_95"] - 1e-9).all()
        assert (out.loc[~out[column], "tstat"].abs() < section["threshold_95"] + 1e-9).all()
    assert 0.0 < out["p_boot"].min() and out["p_boot"].max() <= 1.0


def test_build_uses_the_block_bootstrap_for_the_block_hurdle(zoo):
    """`build()` runs `bootstrap_max_t` twice and records both hurdles. On an AR(1)
    panel the block version must be the higher one, so if the block argument ever
    stopped reaching the call the two numbers would collapse onto each other."""
    *_, summary = zoo
    iid = summary["bootstrap"]["iid"]["threshold_95"]
    blk = summary["bootstrap"]["block"]["threshold_95"]
    assert blk > iid * 1.25


def test_dependence_block_drops_incomplete_predictors(zoo):
    """`_dependence` balances on the last 300 months, which excludes RAGGED."""
    *_, summary = zoo
    dep = summary["dependence"]
    assert dep["balanced_predictors"] == len(NAMES) - 1
    assert dep["balanced_months"] == 300
    assert dep["n_pairs_all"] == len(NAMES) * (len(NAMES) - 1) // 2
    assert 0 < dep["effective_independent_balanced"] <= dep["balanced_predictors"]


def test_post_publication_denominators(zoo):
    """Only predictors with at least MIN_POST_MONTHS after their published sample
    enter the decay statistics, which is what excludes SHORTPOST."""
    *_, out, summary = zoo
    post = summary["post_publication"]
    assert post["min_post_months"] == analysis.MIN_POST_MONTHS
    assert post["n_with_post_sample"] == len(NAMES) - 1
    assert int((out["post_n"] >= analysis.MIN_POST_MONTHS).sum()) == len(NAMES) - 1
    assert 0.0 <= post["frac_ins_sig_survive_post"] <= 1.0


def test_decay_ratio_is_defined_exactly_where_documented(zoo):
    """`decay_ratio` needs >= 60 post-sample months *and* a positive in-sample mean,
    so NEG (mean -0.53%/mo) and SHORTPOST (no post-sample) are NaN rather than zero.
    `frac_decay_negative` and the median ratio divide by that subset, not by the zoo."""
    *_, out, _ = zoo
    documented = (out["post_n"] >= analysis.MIN_POST_MONTHS) & \
                 (out["ins_mean_pct"] / 100.0 > 0.0)
    assert (out["decay_ratio"].notna() == documented).all()
    assert np.isnan(out.loc["NEG", "decay_ratio"]) and np.isnan(out.loc["SHORTPOST", "decay_ratio"])


def test_decay_ratio_divides_the_in_sample_window_only(zoo):
    *_, out, _ = zoo
    ins = out.loc["STRONG", "ins_mean_pct"] / 100.0
    post = out.loc["STRONG", "post_mean_pct"] / 100.0
    assert out.loc["STRONG", "decay_ratio"] == pytest.approx(post / ins, rel=1e-9)


def test_in_sample_window_is_january_to_december_of_the_published_years(zoo):
    *_, out, _ = zoo
    assert out.loc["STRONG", "ins_n"] == 25 * 12          # January 1926 .. December 1950
    assert out.loc["STRONG", "post_n"] == 400 - 25 * 12   # 1951-01 .. 1959-04
    assert out.loc["RAGGED", "ins_n"] == 25 * 12 - 180    # first 180 months are NaN
    assert out.loc["SHORTPOST", "ins_n"] == 400           # published sample ends in 1959
    assert out.loc["SHORTPOST", "post_n"] == 0
    assert np.isnan(out.loc["SHORTPOST", "post_sharpe"])


def test_replication_column_measures_against_the_official_rounded_t(zoo):
    *_, out, summary = zoo
    assert out["ins_absdiff"].to_numpy() == pytest.approx(
        (out["ins_tstat"] - out["ins_tstat_official"]).abs(), abs=1e-12)
    within = int((out["ins_absdiff"] <= analysis.OFFICIAL_ROUNDING).sum())
    assert summary["replication_insample"]["n_within_official_rounding"] == within
    assert summary["replication_insample"]["max_abs_diff"] == pytest.approx(
        float(out["ins_absdiff"].max()), abs=5e-7)


def test_replication_fixture_is_not_trivially_all_significant(zoo):
    """OFFICIAL_T marks MID, BORDER, WEAK and NULLA below 1.96, so the in-sample
    replication column is measured against a mixed benchmark."""
    *_, out, _ = zoo
    assert int((out["ins_tstat_official"].abs() < 1.96).sum()) == 4


# ---- the pure helper, against a hand-written frame -------------------------

def test_frac_ins_sig_survive_counts_only_officially_significant_predictors():
    frame = pd.DataFrame({
        "post_n": [120, 120, 120, 120, 120, 59],
        "ins_tstat_official": [3.0, -2.5, 1.9, 4.0, 0.2, 9.0],
        "post_tstat": [2.0, 2.0, 9.9, 0.1, 9.9, 9.9],
    })
    # Candidate set: post_n >= 60 and |official| >= 1.96 -> rows 0, 1, 3. Of those,
    # |post_t| >= 1.96 -> rows 0 and 1. Row 4 (significant post, not significant in
    # the published sample) and row 5 (too little post-sample) must not move the ratio.
    assert analysis._frac_ins_sig_survive(frame) == pytest.approx(round(2 / 3, 3))


# ---- the units in: percent, decimals, and what a wrong divide does ---------

def test_load_inputs_converts_percent_to_decimals(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "RAW", write_raw(tmp_path, {"AAA": [0.63, 3.25, -1.5, 0.1]}))
    panel, sigdoc, official = analysis.load_inputs()
    assert panel["AAA"].tolist() == pytest.approx([0.0063, 0.0325, -0.015, 0.001])
    assert panel.abs().max().max() < 1.0
    assert list(sigdoc.index) == ["AAA"]
    assert official.loc["AAA", "tstat"] == pytest.approx(1.23)


def test_load_inputs_refuses_a_month_worse_than_minus_one_hundred_percent(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "RAW", write_raw(tmp_path, {"AAA": [0.63, -150.0, 1.5, 0.1]}))
    with pytest.raises(ValueError, match="must be decimals"):
        analysis.load_inputs()


def test_the_guard_does_not_notice_an_already_decimal_panel(tmp_path, monkeypatch):
    """The README says the pipeline "refuses to continue if any value is below -100%",
    and it does -- but a panel that arrived in decimals is divided again in silence.
    The guard checks magnitude, never units, so it cannot catch that mistake."""
    monkeypatch.setattr(analysis, "RAW", write_raw(tmp_path, {"AAA": [0.0063, -0.015, 0.0325, 0.001]}))
    panel, _, _ = analysis.load_inputs()
    assert panel["AAA"].tolist() == pytest.approx([0.000063, -0.00015, 0.000325, 0.00001])


def test_leaving_the_panel_in_percent_destroys_the_log_return_surface(zoo):
    """The reason the divide matters downstream. `log1p` of a percent-scale return
    below -1 is NaN, and a cumulative sum never recovers, so one such month blanks the
    remainder of that predictor's path through the hero figure."""
    panel, _, _, out, _ = zoo
    names, finite = figures._cumulative_grid(panel, out)
    assert len(names) == len(NAMES) - 1          # RAGGED has 220 months < HORIZON
    assert np.isfinite(finite).all()
    with np.errstate(invalid="ignore"):
        _, broken = figures._cumulative_grid(panel * 100.0, out)
    assert not np.isfinite(broken).all(axis=0).any()
    for j in range(broken.shape[1]):
        bad = np.flatnonzero(~np.isfinite(broken[:, j]))
        assert bad.size and np.array_equal(bad, np.arange(bad[0], broken.shape[0]))


def test_t_statistics_are_scale_invariant_so_replication_cannot_catch_the_units(zoo):
    """Re-scaling the panel by 100 moves `mean_pct` by exactly 100 and moves nothing
    else: t, p, every correction, the Sharpe, the decay ratio and every pass flag are
    invariant. So the 212/212 replication check proves the *windows* are right and says
    nothing about the *units* -- the divide and the -100% guard are the only things
    standing between a units mistake and a quietly wrong README table."""
    panel, sigdoc, official, out, _ = zoo
    rescaled, _ = analysis.build(panel * 100.0, sigdoc, official, B=100, seed=7)
    for column in ["tstat", "nw_tstat", "p", "sharpe", "ins_tstat", "post_tstat",
                   "decay_ratio", "q_bh", "q_by", "p_holm", "p_bonf", "pass_bh", "pass_bonf"]:
        np.testing.assert_allclose(rescaled[column].to_numpy(), out[column].to_numpy(),
                                   rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=column)
    for column in ["mean_pct", "vol_pct", "ins_mean_pct", "post_mean_pct"]:
        ratio = (rescaled[column] / out[column]).dropna()
        assert np.allclose(ratio, 100.0, rtol=1e-9), column


# ---- the committed artefacts -----------------------------------------------

@pytest.fixture(scope="module")
def committed():
    csv = ROOT / "results" / "factor_stats.csv"
    js = ROOT / "results" / "summary.json"
    if not (csv.exists() and js.exists()):
        pytest.skip("committed artefacts missing")
    return pd.read_csv(csv, index_col=0), json.loads(js.read_text())


def test_committed_artefacts_are_mutually_consistent(committed):
    table, summary = committed
    mt = summary["multiple_testing"]
    assert len(table) == summary["dataset"]["n_predictors"]
    assert mt["bonferroni"] == int(table["pass_bonf"].sum())
    assert mt["holm"] == int(table["pass_holm"].sum())
    assert mt["bh"] == int(table["pass_bh"].sum())
    assert mt["by"] == int(table["pass_by"].sum())
    assert mt["hlz_t_gt_3_0"] == int(table["pass_hlz3"].sum())
    for key, column in [("by_min_abs_t", "pass_by"), ("bh_min_abs_t", "pass_bh"),
                        ("bonf_min_abs_t", "pass_bonf")]:
        assert mt[key] == pytest.approx(float(table.loc[table[column], "tstat"].abs().min()),
                                        abs=5e-4), key


def test_committed_table_satisfies_the_same_nesting(committed):
    table, summary = committed
    alpha = summary["multiple_testing"]["alpha"]
    assert (table["pass_bh"] == (table["q_bh"] <= alpha)).all()
    assert (table["pass_bonf"] <= table["pass_holm"]).all()
    assert (table["pass_holm"] <= table["pass_nominal"]).all()
    assert (table["pass_by"] <= table["pass_bh"]).all()
    assert (table["pass_bh"] <= table["pass_nominal"]).all()
    assert table["tstat"].is_monotonic_decreasing


def test_committed_summary_is_strict_json():
    """`json.dumps` writes a bare `NaN` for an empty selection, which RFC 8259 does not
    allow and `JSON.parse` rejects. A consumer of this file must not need a lenient
    parser, so nothing in it may be NaN or Infinity."""
    blob = (ROOT / "results" / "summary.json").read_text()
    json.loads(blob, parse_constant=lambda token: pytest.fail(f"non-standard token {token}"))
