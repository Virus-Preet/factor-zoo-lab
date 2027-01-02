# Changelog

Notable changes to this repository. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); `v1.0.0` is the first
tag, so there is no earlier release to compare against.

Every SHA below is a commit on `main`. Numbers carry the artefact they were read
from, and the suite checks them: `tests/test_readme.py` pins the README's claims,
and the release notes were generated from this tag's tree.

## [Unreleased]

Work on `main` after `v1.0.0` (published 2026-12-30, tagging `d62e464`).

### Added

- Contributing guide, bug/change issue forms, a pull-request template and an
  `.editorconfig` derived from auditing every tracked text file (`eb7a742`).
- `tests/test_stats.py`: Benjamini–Hochberg, Benjamini–Yekutieli, Holm and
  Bonferroni pinned to values worked out on paper rather than to a restatement of
  each correction's own definition, plus the Newey–West long-run-variance case and
  the block-bootstrap contiguity check (`c1a8319`).
- `tests/test_analysis.py`: the survival table, the summary block and the units in,
  on a synthetic panel built backwards from planted t-statistics. Before this, no
  test reached `src/analysis.py` on a fresh clone or in the CI `tests` job, because
  the only test touching it skips while `data/raw/` is absent (`61402fa`).
- `tests/test_readme.py`: extracts the `pytest` block from `README.md` and asserts
  it against what pytest actually reports, in both data states, plus the file-layout
  block against the tree (`5656902`). Closes #1.
- `ruff.toml` and a `ruff check` step in the CI `tests` job, with ruff pinned to
  0.17.5 because the rule set shifts between releases (`3e0ced2`, `c185665`).
- `src/repro.py`: compares a rebuild against the committed artefacts and writes a
  receipt (`repro-receipt.json`) carrying the verdict, the environment, the raw-input
  digests and the pipeline wall clock. Until now nothing in the repo ever made that
  comparison: `run_all.py` overwrites `results/` and `figures/`, so the `pytest` run
  inside the `reproduce` job only checked the regenerated files against themselves.
- `tests/test_repro.py`: 33 cases that tamper with copies of this repo's own
  artefacts, one field at a time — a survivor count off by one, a reordered CSV row,
  a figure with a new pixel size, a dropped file, an invented file. The gate is the
  thing under test, so a comparator that passed everything would fail here
  (`bb44dbd`).
- The `reproduce` job now snapshots `results/` and `figures/` before the rebuild,
  gates the job on the receipt, and publishes it in the run summary (`50a819f`,
  `6a35a4f`). First end-to-end proof, CI run 53310964281 on `6a35a4f`,
  `ubuntu-latest`, Python 3.13.18, numpy 2.5.4, pandas 3.1.1: **8 artefacts
  identical, 0 drift** — 47 JSON fields, 8,268 CSV cells and all six figures
  byte-for-byte — with `pipeline_seconds` 12 s including the 2.7 MB fetch.

### Fixed

- `src/repro.py` graded an integer CSV cell as a measurement: `n_months` coming back
  as 1188 where 1187 was committed landed inside the allowance, because the tolerance
  is one step in the last written digit and an integer's last digit is the ones place.
  The README has always promised counts get no allowance, and the JSON path honoured
  it — integers parse as `int`, not `Decimal` — but a CSV is all strings, so nothing
  distinguished a count from a float. Cells written without a fractional digit are now
  exact, which also covers the publication-year column. Four new cases in
  `tests/test_repro.py` pin it (38 in the file, 96 collected).
- Related: a cell or field that turned into `nan` made the comparator raise
  `TypeError: conversion from str to Decimal is not supported` instead of reporting
  drift — the tolerance asks for one step in a digit that `nan` does not have. A
  non-finite value is now `NOT_FINITE_WHY` drift, with the same message on both paths.
- `README.md` published a test count that no checkout produced — 15 against a
  fresh clone's 14 passed + 1 skipped — and nothing failed when the two drifted.
  Now pinned (`5656902`, issue #1).
- The README pin above only worked in one of the two data states. It compared the
  single `$ pytest -q` line against *this checkout's* state, and the only job that
  has `data/raw/` present is `reproduce` — where it failed on that job's first-ever
  run, asking the README to print `91 passed`. The README now shows both commands
  with their own line, the test checks each against the state it labels, and a
  second test reads the "exactly one data-gated skip" assumption back out of the
  test sources instead of trusting it (`88bd5f3`).

### Changed

- The `reproduce` job's receipt step passes `--pipeline-seconds` through two explicit
  branches instead of an unquoted split variable: the old form relies on the shell
  word-splitting `${timing:-}`, which bash does and zsh does not, so replaying the step
  outside a runner failed with `unrecognized arguments: --pipeline-seconds 255`. Both
  branches, both summary renderings and the drift table were then replayed locally
  against a rebuild in a scratch directory.
- Import blocks sorted; `from src import stats as st` removed from
  `tests/test_analysis.py` as unused (`7899df8`). No behaviour change; the suite
  reported 56 passed, 1 skipped before and after.
- The `reproduce` job's suite step is renamed to "Check the regenerated artefacts
  are self-consistent" and moved below the receipt, so a broken documentation pin
  can no longer hide the drift answer (`6a35a4f`). `timeout-minutes: 30` added:
  a hung HuggingFace download previously had six hours to sit on.

## [1.0.0] - 2026-12-30

First tagged release: replication of the factor-zoo multiple-testing problem on the
public Chen–Zimmermann *Open Source Asset Pricing* panel. Tag `98e9132` on commit
`d62e464`, published as GitHub release `v1.0.0`.

### Added

- `src/fetch_data.py`: pinned download of the 212-predictor panel — 1,200 months,
  1926-01-30 to 2025-12-31 — against a named data release and commit, verified with
  a SHA-256 manifest.
- `src/stats.py`: one-sample t-statistics, Newey–West (6-lag Bartlett), and the four
  corrections (Bonferroni, Holm, Benjamini–Hochberg, Benjamini–Yekutieli) beside the
  Harvey–Liu–Zhu |t| > 3 hurdle.
- `src/analysis.py`: the survival table and `results/summary.json`. In-sample
  replication of the source's own `tstat` holds for 212 of 212 predictors with a
  maximum absolute difference of 0.004975 (`results/summary.json#replication_insample`,
  i.e. the source's two-decimal rounding).
- `src/analysis.py` joint null: 5,000-draw month-wise bootstrap (seed 20261226)
  giving a 95% hurdle of |t| = 3.442 i.i.d. and 4.074 in 12-month blocks, against 85
  survivors versus 107 (`results/summary.json#bootstrap`).
- Post-publication decay over the 211 predictors with at least 60 months after their
  published sample: 68.8 bp → 33.5 bp mean monthly return, median t 3.30 → 1.37
  (`results/summary.json#post_publication`).
- `src/figures.py`: six figures from the committed artefacts.
- GitHub Actions: `pytest` on push/PR (`d62e464`), a weekly full-pipeline
  reproducibility run with artefact upload, and the badges in the README.
  `results/` and `src/` are byte-identical in this tag's tree and on `main` today
  (`git diff --stat v1.0.0..HEAD -- results/ src/` is empty), so the numbers above
  read the same in both.
