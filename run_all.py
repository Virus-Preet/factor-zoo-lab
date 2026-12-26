"""Fetch the pinned data, build the survival table and draw every figure.

    python run_all.py            # fetch if missing, then analyse + plot
    python run_all.py --force    # re-download the inputs first
"""
from __future__ import annotations

import json
import sys

from src import analysis, fetch_data, figures


def main() -> None:
    force = "--force" in sys.argv
    fetch_data.fetch(force=force)
    panel, sigdoc, official = analysis.load_inputs()
    table, summary = analysis.build(panel, sigdoc, official)
    analysis.write(table, summary)
    paths = figures.make_all(panel, table, summary)

    print(json.dumps(summary, indent=2))
    print(f"\n{len(table)} predictors -> results/factor_stats.csv")
    for p in paths:
        print(f"figure -> {p.relative_to(analysis.ROOT)}")


if __name__ == "__main__":
    main()
