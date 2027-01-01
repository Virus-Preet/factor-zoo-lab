# Contributing

This repository is a replication with a published set of numbers. The artefacts
in `results/` and the figures in `figures/` are the product, and every claim in
`README.md` is meant to be re-derivable from them. So the bar for a change is not
"does it run", it is "does the README still say only what the artefacts support".

## Set up

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` is `==` pinned on purpose: those are the versions that produced
the committed `results/` and `figures/`. A dependency change is therefore a results
change. Continuous integration installs the same file and runs the suite on the
Python version named in `.github/workflows/ci.yml`; if you develop against a
different one, say so in the pull request, because the numbers are yours to defend.

## Run it

```bash
python -m pytest -q     # unit tests, plus the end-to-end replication check
python run_all.py       # fetch from the pinned commit -> analyse -> figures
```

Expect **one skip on a fresh clone**. `test_pipeline_replicates_the_official_in_sample_tstats`
is skipped while `data/raw/PredictorLSretWide.parquet` is absent, because the raw
panel is git-ignored rather than shipped. Run `python src/fetch_data.py` (or
`run_all.py`) and it turns into a real test. A green suite that reports that skip is
the correct state of a clean clone, not a broken one.

## Where to start

The open issues labelled `known-limitation` are the honest gaps, and each one ends in
an acceptance criterion written as a command or a named test, so it can be worked cold.
Read the README's Limitations section before proposing anything: several apparent
bugs are documented scope.

## Rules that decide whether a pull request lands

1. **Never hand-edit `results/` or `figures/`.** Change `src/` and regenerate with
   `python run_all.py`, so the diff is pipeline output and not a typed-in number.
2. **A number in `README.md` has to name the artefact it came from**
   (`results/summary.json`, `results/factor_stats.csv`). If your change moves a
   number, update every place it appears in the same commit — the Headline table,
   *What the numbers say*, and *Decay after publication* quote the same values.
   Nothing in `tests/` checks the prose yet, so this rule is currently enforced by
   review rather than by CI.
3. **Conventional Commits** (`fix:`, `test:`, `docs:`, `perf:`, `ci:`, `chore:`),
   one logical change per commit, the *why* in the body.
4. **No new runtime dependency without an issue first.** Same reasoning as the pins:
   a new library is a new way for the numbers to move.
5. **Keep `run_all.py` out of the push job.** The `tests` job is meant to stay fast
   and work offline; the network-bound `reproduce` job exists for exactly that work
   and runs only on schedule or dispatch, which is what the `if:` in
   `.github/workflows/ci.yml` is for.
6. **Watch the units.** `src/analysis.py` divides the published panel by 100 on the
   way in, because the source file stores monthly returns in percent while
   everything downstream works in decimals; it raises rather than proceeding if that
   conversion has already happened. Reordering or duplicating that division is the
   easiest way to quietly break the replication.

## Formatting

`.editorconfig` carries the rules the committed tree already follows: LF endings,
no tabs, a final newline, four spaces in Python, two in YAML, JSON and Markdown. It
is applied by the editor, not by CI, so check your diff for whitespace noise before
requesting review. README prose is wrapped by hand — leave the wrapping of lines you
did not need to touch alone, so the diff stays reviewable.

## Asking for help

Open an issue. The most useful report pastes the exact command, the raw output, and
`git rev-parse HEAD`, unsummarised.
