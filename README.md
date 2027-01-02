# Factor Zoo Replication Lab

[![CI](https://github.com/Virus-Preet/factor-zoo-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Virus-Preet/factor-zoo-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Reproduces 212/212 published t-stats](https://img.shields.io/badge/replication-212%2F212%20t--stats-brightgreen)](#validation-exact-replication-of-the-published-t-statistics)

A replication of the factor-zoo multiple-testing problem on the full public
Chen–Zimmermann *Open Source Asset Pricing* panel: **212 long-short predictors,
1,200 months (1926-01 → 2025-12)**. Every predictor gets a t-statistic, five
multiple-testing corrections, a joint bootstrap null, and an out-of-sample
split against its published sample.

The pipeline reproduces the dataset's own published t-statistics exactly
(212 of 212, to the rounding of the source file), so everything downstream is
built on verified inputs rather than on re-derived numbers.

![ordered surface](figures/fig1_ordered_surface_3d.png)

## Headline

| Test | Survivors |
| --- | --- |
| Uncorrected \|t\| > 1.96 | 174 / 212 (82%) |
| Benjamini–Hochberg FDR 5% | 167 (79%) |
| Benjamini–Yekutieli FDR 5% | 149 (70%) |
| Harvey–Liu–Zhu \|t\| > 3.0 | 134 (63%) |
| Bootstrap max-t 95%, i.i.d. months (\|t\| > 3.44) | 107 (50%) |
| Holm FWER 5% | 102 (48%) |
| Bonferroni FWER 5% | 96 (45%) |
| Bootstrap max-t 95%, 12-month blocks (\|t\| > 4.07) | 85 (40%) |

The median predictor in this zoo has a full-sample t-statistic of **3.49**, and
only 6 of 212 have a negative mean. Naive significance is not the interesting
question here; the interesting question is how much of the zoo survives once
you pay for the fact that 212 things were tested.

![survival counts](figures/fig4_survival_counts.png)

### What the numbers say

- **The zoo is not independent.** Over the 194 predictors with complete data in
  the last 300 months, the mean pairwise correlation is 0.047 and the
  participation-ratio effective count of independent bets is **12.3**, not 194.
  That is why the joint bootstrap hurdle (|t| > 3.44) sits below the Bonferroni
  one (|t| > 3.75): the max of ~12 effectively independent tests is smaller
  than the max of 212 independent ones.
- **The strongest predictors are not the famous ones.** The top of the table is
  dividend seasonality, a trend factor, earnings-announcement returns and
  short-term reversal. The canonical value and momentum portfolios sit far
  below them: book-to-market ranks 58th (t = 5.06) and 12-month momentum 95th
  (t = 3.75) out of 212.
- **Published edges decay.** After each predictor's published sample ends, the
  mean monthly return falls from 68.8 bp to 33.5 bp (−51%), the median t-stat
  falls from 3.30 to 1.37, and only 40% of the in-sample-significant predictors
  are still significant out of sample.

![t-stat thresholds](figures/fig3_tstat_thresholds.png)

## Data and provenance

| Item | Value |
| --- | --- |
| Source | [Open Source Asset Pricing — CrossSection](https://huggingface.co/datasets/OpenSourceAP/CrossSection) (Chen & Zimmermann, [openassetpricing.com](https://www.openassetpricing.com/data/)) |
| Release | `Data-Release-2026.10`, commit `ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40` (pinned in `src/fetch_data.py`) |
| Licence | CC-BY-4.0 |
| Files | `PredictorLSretWide.parquet` (212 predictors × 1,200 monthly long-short returns), `SignalDoc.csv` (authors, year, journal, economic category, original sample years), `PredictorSummary.xlsx` (official per-predictor stats) |

The published return file stores monthly returns **in percent**; `load_inputs()`
converts to decimals and refuses to continue if any value is below −100%.

## Validation: exact replication of the published t-statistics

Each predictor's in-sample window is taken from `SignalDoc.csv`
(`SampleStartYear` January → `SampleEndYear` December). Recomputing the
one-sample t-statistic on that window reproduces the official `tstat` column of
`PredictorSummary.xlsx` for **212 of 212 predictors**, with a maximum absolute
difference of **0.004975** — i.e. the source's own two-decimal rounding.

```
$ pytest -q                                   # fresh clone, data/raw/ absent
95 passed, 1 skipped

$ python src/fetch_data.py && pytest -q       # with the inputs fetched
96 passed
```

96 tests. The one skip is the end-to-end replication check, which needs the
git-ignored inputs in `data/raw/` — fetch them and it runs too.
`tests/test_readme.py` pins both lines above against what pytest really reports
in each data state.

`tests/test_stats.py` also checks the t-statistic against
`scipy.stats.ttest_1samp`, each correction against hand-computed values as well
as its own definition, and the bootstrap's observed statistics against the direct
computation. `tests/test_analysis.py` covers the survival table, the summary
block and the units on a synthetic panel, so it runs without the inputs.
`tests/test_repro.py` (38 cases) turns the reproducibility gate described under
[Reproduce](#reproduce) against deliberate edits — copies of the committed
artefacts, tampered one field at a time, so a gate that silently passes
everything cannot survive it.

## Method

**Statistic.** For each predictor, the one-sample t-statistic of the monthly
long-short return, `t = mean / (sd / sqrt(n))`, two-sided p-value from
`t(n-1)`. A Newey–West (6-lag Bartlett) t-statistic is reported alongside as a
robustness column.

**Corrections.** Bonferroni, Holm (1979) step-down, Benjamini–Hochberg (1995)
FDR, Benjamini–Yekutieli (2001) FDR under arbitrary dependence, and the
Harvey–Liu–Zhu (2016) hurdle of |t| > 3.0.

**Joint bootstrap.** Every predictor is demeaned, which makes the null of "no
predictability anywhere in the zoo" literally true. Whole months are then
resampled *jointly across all 212 predictors*, which preserves their
cross-sectional correlation — the reason a single-factor p-value is not a valid
test in a zoo. 5,000 replications, seed 20261226. The 95th percentile of the
resampled maximum t-statistic is the family-wise hurdle; per-predictor
bootstrap p-values come from the same draws. A moving-block variant (12-month
blocks) is reported for serial dependence.

**Out of sample.** The post-publication window is every month after the
predictor's published sample ends; predictors with fewer than 60 post-sample
months are dropped from the decay statistics.

## Results

### The ordered surface

The hero figure plots the cumulative log return of each predictor's long-short
portfolio over its first 20 years, with the 209 predictors that have at least
240 months of history ordered left-to-right by full-sample t-statistic. The
ridge decays from the strongest predictors on the left to the flat, noisy
right-hand tail — but the tail is not empty, and the left edge is not a
monotone staircase. Height is clipped at the 2nd/98th percentile so a single
outlier does not flatten the rest.

![heatmap](figures/fig2_ordered_surface_heatmap.png)

Grouped by survival, the 149 Benjamini–Yekutieli survivors compound to roughly
+130% over 20 years on average while the 60 non-survivors reach about +41%,
with heavily overlapping 10–90% bands:

![survivor paths](figures/fig5_survivor_paths.png)

### Strongest predictors (full sample)

| Predictor | What it is | Year | t | Sharpe | Months |
| --- | --- | --- | --- | --- | --- |
| `DivSeason` | Dividend seasonality | 2013 | 14.44 | 1.45 | 1,187 |
| `TrendFactor` | Trend factor | 2016 | 13.94 | 1.40 | 1,198 |
| `AnnouncementReturn` | Earnings announcement return | 1996 | 13.92 | 1.89 | 652 |
| `STreversal` | Short-term reversal | 1990 | 13.74 | 1.37 | 1,199 |
| `IndRetBig` | Industry return of big firms | 2007 | 12.38 | 1.24 | 1,199 |
| `SmileSlope` | Put volatility minus call volatility | 2011 | 10.82 | 2.08 | 324 |
| `EarningsStreak` | Earnings surprise streak | 2012 | 10.62 | 1.65 | 494 |
| `DivYieldST` | Predicted dividend yield next month | 1979 | 10.55 | 1.06 | 1,193 |
| `DelFINL` | Change in financial liabilities | 2005 | 10.43 | 1.22 | 882 |
| `ChTax` | Change in taxes | 2011 | 10.11 | 1.27 | 759 |

The full 212-row table with every statistic, corrected p-value and pass flag is
[`results/factor_stats.csv`](results/factor_stats.csv); the aggregate numbers are
in [`results/summary.json`](results/summary.json).

### Decay after publication

![post-publication decay](figures/fig6_post_publication_decay.png)

| Measure | In published sample | After it |
| --- | --- | --- |
| Mean monthly return | 68.8 bp | 33.5 bp |
| Median t-statistic | 3.30 | 1.37 |

Of the 211 predictors with at least five years of post-sample data, 208 also have
a positive in-sample mean, so the ratio is defined for them: the median
post/in-sample mean-return ratio is 0.42 and 12% of those 208 have a negative
post-sample mean. This is the same direction as McLean & Pontiff (2016), who
report a 58% post-publication decline in long-short returns.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py      # fetch (~2.7 MB, pinned commit) -> analyse -> figures
pytest -q
```

Raw inputs live in `data/raw/` (git-ignored, re-downloaded from the pinned commit
on a fresh clone); results and figures are committed.

### The reproducibility receipt

`run_all.py` *overwrites* `results/` and `figures/`, so a green `pytest` after it
proves the regenerated files are self-consistent — it never sees what was
committed. `src/repro.py` closes that gap, and the weekly `reproduce` job runs it
against a snapshot taken before the rebuild:

```bash
mkdir baseline && cp -R results figures baseline/
python run_all.py
python -m src.repro --baseline baseline --out repro-receipt.json   # exit 1 on drift
```

Every artefact is graded `identical`, `within-tolerance` or `drift`. A number may
move by one step in its own last written digit: two floats that round to adjacent
values are one bit of reduction order apart, which is what BLAS and libm do
between platforms. A number written without a fractional digit gets no allowance at
all: in `factor_stats.csv` a count and a measurement are both just text, and the
decimal point is the only thing that tells them apart. Counts, dates, labels, column
names and row order are therefore exact — a survivor count off by one is a result
change, and the job fails — and so is a cell that stops being a finite number.
Figures are graded on pixel geometry instead of bytes, because PNG output depends
on the renderer build; their SHA-256s are recorded either way. The receipt also
carries the environment under test and the digest of every raw input the rebuild
consumed, so a claim about this repo can be tied to a specific run.

[`repro-receipt.json`](repro-receipt.json) is kept in the tree as the last
verified result — CI run
[53310964281](https://github.com/Virus-Preet/factor-zoo-lab/actions/runs/53310964281)
on `6a35a4f`, `ubuntu-latest`, Python 3.13.18, numpy 2.5.4, pandas 3.1.1:

> **identical** — 8 artefacts, 0 within-tolerance, 0 drift: all 47 fields of
> `results/summary.json`, all 8,268 cells of `results/factor_stats.csv`, and all
> six figures byte-for-byte. The figures matching on the byte level is the
> surprising half; that part is not gated, only recorded.

The same run's `pipeline_seconds` is **12 s** cold, the 2.7 MB fetch included.
With the inputs cached it is about 5 s — 4.8 s measured locally at the pinned
versions on macOS/arm64, in the same session as the CI number above.

```
src/fetch_data.py       pinned download + sha256 manifest
src/stats.py            t-stats, corrections, joint bootstrap null
src/analysis.py         survival table + summary.json
src/figures.py          six figures
src/repro.py            committed-vs-rebuilt receipt
tests/test_stats.py     unit tests + end-to-end replication check
tests/test_analysis.py  survival table, summary block, units in
tests/test_readme.py    README claims pinned to the tree
tests/test_repro.py     the receipt gate, tamper-tested
```

## Limitations

- **This is a curated zoo.** The 212 predictors are the ones the OSAP authors
  could replicate, not every published factor. The counts answer "how much of
  the replicated zoo survives correction", not "how many factors exist".
- **No costs.** The published long-short returns are used as-is; no transaction
  costs are applied anywhere, so every number is gross.
- **Ragged histories.** Each predictor is tested on its own available sample
  (197 to 1,200 months, median 864). The corrections treat the 212 resulting
  p-values as one family.
- **The i.i.d. bootstrap resamples months**, so it assumes months are
  exchangeable; the 12-month block variant is the robustness check and gives a
  materially higher hurdle (4.07 vs 3.44).
- **Sample windows differ.** In-sample t-statistics use the original paper's
  window; full-sample t-statistics use all available data. The corrections are
  applied to the full-sample family only.
- Research code, not investment advice.

## References

- Chen, A. Y. and Zimmermann, T. — *Open Source Asset Pricing*, data release
  2026.10 ([dataset](https://huggingface.co/datasets/OpenSourceAP/CrossSection),
  [site](https://www.openassetpricing.com/data/)).
- Harvey, C. R., Liu, Y. and Zhu, H. (2016), "…and the Cross-Section of Expected
  Returns", *Review of Financial Studies* 29(1) — the |t| > 3.0 hurdle.
- McLean, R. D. and Pontiff, J. (2016), "Does Academic Research Destroy Stock
  Return Predictability?", *Journal of Finance* — 26% out-of-sample and 58%
  post-publication decline in long-short returns.
- Benjamini, Y. and Hochberg, Y. (1995); Benjamini, Y. and Yekutieli, D. (2001);
  Holm, S. (1979) — the multiple-testing corrections implemented in `src/stats.py`.

## Licence

Code: MIT — see [`LICENSE`](LICENSE). Data: the pinned OSAP inputs are CC-BY-4.0
and are **not** redistributed here; `run_all.py` downloads them from the pinned
commit, so please cite Chen & Zimmermann if you reuse the panel.
