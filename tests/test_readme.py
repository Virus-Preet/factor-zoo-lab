"""The README's claims about this repository, pinned to the tree.

The Validation block used to say `15 passed` while a fresh clone reported 14
passed + 1 skipped, and nothing failed when the two drifted apart. Collection is
read with `--collect-only`, which executes nothing, so the subprocess cannot
recurse into this test.
"""
from __future__ import annotations

import functools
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


@functools.lru_cache(maxsize=1)
def collect() -> tuple[str, ...]:
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] or run.stderr[-2000:]
    return tuple(line for line in run.stdout.splitlines() if "::" in line)


def expected_summary(collected: int, raw_present: bool) -> str:
    """The last line of `pytest -q` for a checkout in the given data state."""
    skipped = 0 if raw_present else 1
    passed = collected - skipped
    return f"{passed} passed" if not skipped else f"{passed} passed, {skipped} skipped"


# The README documents both data states, because a checkout with the inputs
# fetched and a fresh clone do not report the same line. The `reproduce` job runs
# with the inputs present, so a single-state pin can only ever be right half the
# time — it reddened that job on its first run, 2027-01-02.
README_COMMANDS = {
    "pytest -q": False,
    "python src/fetch_data.py && pytest -q": True,
}


def readme_blocks() -> dict[str, str]:
    """`$ command` lines in the README mapped to the output line printed below them."""
    lines = README.splitlines()
    return {lines[i][2:].split("#")[0].strip(): lines[i + 1].strip()
            for i in range(len(lines) - 1) if lines[i].startswith("$ ")}


def test_every_pytest_block_is_what_pytest_reports_in_that_state():
    blocks = readme_blocks()
    collected = len(collect())
    for command, raw_present in README_COMMANDS.items():
        want = expected_summary(collected, raw_present)
        assert command in blocks, f"the README no longer shows `$ {command}`"
        assert blocks[command] == want, (
            f"README prints {blocks[command]!r} for `$ {command}`, "
            f"pytest reports {want!r} in that state")


def test_the_two_state_skip_model_is_still_true_of_the_sources():
    """`expected_summary` hard-codes one data-gated test. A second one would make
    the README's with-data line wrong without failing anything, so the count is
    read back out of the test files."""
    gated = [f"{p.name}:{n}" for p in (ROOT / "tests").glob("*.py")
             for n, line in enumerate(p.read_text().splitlines(), 1)
             if line.strip().startswith("@pytest.mark.skipif") and "data" in line]
    assert len(gated) == 1, f"expected exactly one data-gated skip, found {gated}"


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
