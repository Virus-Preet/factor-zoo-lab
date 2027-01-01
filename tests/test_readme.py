"""The README's claims about this repository, pinned to the tree.

The Validation block used to say `15 passed` while a fresh clone reported 14
passed + 1 skipped, and nothing failed when the two drifted apart. Collection is
read with `--collect-only`, which executes nothing, so the subprocess cannot
recurse into this test.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()

# The one skip is the end-to-end replication check, gated on the git-ignored raw
# panel. `src/fetch_data.py` is what creates that file.
RAW_PANEL = ROOT / "data" / "raw" / "PredictorLSretWide.parquet"


def collect() -> list[str]:
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] or run.stderr[-2000:]
    return [line for line in run.stdout.splitlines() if "::" in line]


def expected_summary(collected: int, raw_present: bool) -> str:
    """The last line of `pytest -q` for this checkout's data state."""
    skipped = 0 if raw_present else 1
    passed = collected - skipped
    return f"{passed} passed" if not skipped else f"{passed} passed, {skipped} skipped"


def test_pytest_block_is_what_pytest_actually_reports():
    block = re.search(r"^\$ pytest -q\n(.+?)$", README, re.MULTILINE)
    assert block, "the `$ pytest -q` block is gone from the README"
    want = expected_summary(len(collect()), RAW_PANEL.exists())
    assert block.group(1) == want, (
        f"README prints {block.group(1)!r} for this data state, pytest reports {want!r}"
    )


def test_readme_states_the_collected_total_and_the_skip_condition():
    collected = len(collect())
    assert f"{collected} tests" in README, "the collected total drifted out of the README"
    if not RAW_PANEL.exists():
        assert "fetch_data" in README, "the README must say how to clear the skip"


def test_layout_block_names_every_shipped_module_and_nothing_missing():
    block = re.search(r"```\nsrc/fetch_data\.py.*?```", README, re.DOTALL)
    assert block, "the layout block is gone from the README"
    quoted = set(re.findall(r"[\w/]+\.py", block.group(0)))
    shipped = {
        str(p.relative_to(ROOT))
        for p in (ROOT / "src").rglob("*.py")
        if p.name != "__init__.py"
    } | {str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("*.py")}
    assert quoted <= shipped, f"README lists files that are not in the tree: {quoted - shipped}"
    assert shipped <= quoted, f"shipped modules missing from the README: {shipped - quoted}"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
