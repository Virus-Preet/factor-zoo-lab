"""The reproducibility gate, turned against deliberate edits.

A gate that never fails is indistinguishable from a gate that is not wired up, so
every status `src/repro.py` can emit is forced here on a copy of this repo's real
artefacts. The three cases that would silently pass a weaker comparator are the
point: a survivor *count* off by one, a row *reordering* in the CSV, and a figure
that comes back at a different pixel size.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src import repro

ROOT = Path(__file__).resolve().parent.parent


def tree(tmp_path: Path) -> tuple[Path, Path]:
    """A committed snapshot (baseline) and a rebuilt tree (work) that start equal."""
    baseline, work = tmp_path / "baseline", tmp_path / "work"
    for d in (baseline, work):
        (d / "results").mkdir(parents=True)
        shutil.copy(ROOT / "results" / "summary.json", d / "results" / "summary.json")
        shutil.copy(ROOT / "results" / "factor_stats.csv", d / "results" / "factor_stats.csv")
    for name in ("fig1_ordered_surface_3d.png", "fig6_post_publication_decay.png"):
        for d in (baseline, work):
            (d / "figures").mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "figures" / name, d / "figures" / name)
    return baseline, work


def patch_json(work: Path, old: str, new: str) -> None:
    p = work / "results" / "summary.json"
    text = p.read_text()
    assert old in text, f"{old!r} is not in the committed summary.json — the fixture moved"
    p.write_text(text.replace(old, new, 1))


def patch_csv_cell(work: Path, old: str, new: str) -> None:
    p = work / "results" / "factor_stats.csv"
    text = p.read_text()
    assert old in text, f"{old!r} is not in the committed factor_stats.csv — the fixture moved"
    p.write_text(text.replace(old, new, 1))


def verdict_of(baseline: Path, work: Path) -> dict:
    return repro.build(baseline, work)


# ---- the clean case ---------------------------------------------------------

def test_an_untouched_rebuild_is_identical(tmp_path):
    baseline, work = tree(tmp_path)
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "identical", receipt["artefacts"]
    assert receipt["summary"].startswith("4 artefacts")


def test_receipt_names_the_environment_and_the_inputs(tmp_path):
    baseline, work = tree(tmp_path)
    receipt = verdict_of(baseline, work)
    for key in ("python", "platform", "numpy", "pandas", "commit"):
        assert key in receipt["environment"]
    # data/raw/ is git-ignored, so a local checkout has no manifest to report.
    assert receipt["inputs"] is None or "files" in receipt["inputs"]


# ---- results/*.json ---------------------------------------------------------

@pytest.mark.parametrize("old,new,expect", [
    ('"bh": 167,', '"bh": 166,', "drift"),            # one survivor, wrong count
    ('"bh": 167,', '"bh": 267,', "drift"),            # a digit in the last place of 3 digits
    ('"median_t": 3.486,', '"median_t": 3.487,', "within-tolerance"),
    ('"median_t": 3.486,', '"median_t": 3.491,', "drift"),
    ('"max_abs_diff": 0.004975', '"max_abs_diff": 0.004976', "within-tolerance"),
    ('"max_abs_diff": 0.004975', '"max_abs_diff": 0.005012', "drift"),
    ('"mean_pairwise_corr_all": 0.044,', '"mean_pairwise_corr_all": 0.0440,', "within-tolerance"),
    ('"first_month": "1926-01-30"', '"first_month": "1926-02-01"', "drift"),
])
def test_json_leaves_graded_as_expected(tmp_path, old, new, expect):
    baseline, work = tree(tmp_path)
    patch_json(work, old, new)
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == expect, receipt["artefacts"]


def test_json_drift_reports_the_field_and_both_values(tmp_path):
    baseline, work = tree(tmp_path)
    patch_json(work, '"n_pass": 107,', '"n_pass": 108,')
    art = [a for a in verdict_of(baseline, work)["artefacts"] if a["status"] == "drift"][0]
    worst = art["worst_fields"][0]
    assert worst["field"].endswith("iid.n_pass")
    assert (worst["committed"], worst["rebuilt"]) == ("107", "108")


def test_a_field_the_rebuild_drops_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch_json(work, '"median_t": 3.486,', '"median_t_renamed": 3.486,')
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "field no longer written" in json.dumps(receipt["artefacts"])


def test_a_field_only_the_rebuild_writes_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch_json(work, '"median_t": 3.486,', '"median_t": 3.486, "surprise": 1,')
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "field the pipeline does not write" in json.dumps(receipt["artefacts"])


def test_type_change_without_value_change_is_drift(tmp_path):
    """`134` and `134.0` are the same number and different results: one says the
    pipeline counted, the other says it averaged."""
    baseline, work = tree(tmp_path)
    patch_json(work, '"hlz_t_gt_3_0": 134,', '"hlz_t_gt_3_0": 134.0,')
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_a_non_finite_rebuild_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch_json(work, '"median_t": 3.486,', '"median_t": NaN,')
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert repro.NOT_FINITE_WHY in json.dumps(receipt["artefacts"])


def test_equal_json_documents_with_reordered_keys_are_identical(tmp_path):
    """json.dumps emits insertion order; a rebuilt dict may well order differently."""
    baseline, work = tree(tmp_path)
    p = work / "results" / "summary.json"
    data = json.loads(p.read_text())
    p.write_text(json.dumps({k: data[k] for k in sorted(data)}, indent=2) + "\n")
    assert verdict_of(baseline, work)["verdict"] == "identical"


# ---- results/*.csv ----------------------------------------------------------

def test_csv_last_digit_flip_is_within_tolerance(tmp_path):
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "14.4376", "14.4377")
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "within-tolerance"
    assert "1 within one last digit" in _detail(receipt, "results/factor_stats.csv")


def test_csv_change_beyond_the_last_digit_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "14.4376", "14.4476")
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_csv_count_cell_off_by_one_is_drift(tmp_path):
    """`n_months` is a count, but in a CSV every cell is a string, so the only thing
    that can tell it from a measurement is that it was written without a fractional
    digit. Without that check a panel losing one month read as within-tolerance."""
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "1187", "1188")
    art = [a for a in verdict_of(baseline, work)["artefacts"] if a["path"] == "results/factor_stats.csv"][0]
    assert art["status"] == "drift"
    assert art["worst_fields"][0]["why"] == repro.INTEGRAL_WHY
    assert art["worst_fields"][0]["field"] == "row 1 col n_months"


def test_csv_year_cell_is_drift(tmp_path):
    """A publication year is a label that happens to be an integer."""
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "Hartzmark and Salomon,2013,", "Hartzmark and Salomon,2014,")
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_csv_non_finite_cell_is_drift_not_a_crash(tmp_path):
    """A rebuild that divides by a zero standard deviation writes `nan` where a
    number was. The tolerance is one step in a digit, which `nan` has none of, so
    it must land in drift instead of raising inside the comparator."""
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "14.4376", "nan")
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert repro.NOT_FINITE_WHY in json.dumps(receipt["artefacts"])


def test_json_count_message_names_the_kind_of_value(tmp_path):
    """A red run has to say why, and 'not a number' is the wrong reason for 167->166."""
    baseline, work = tree(tmp_path)
    patch_json(work, '"bh": 167,', '"bh": 166,')
    art = [a for a in verdict_of(baseline, work)["artefacts"] if a["status"] == "drift"][0]
    assert art["worst_fields"][0]["why"] == repro.INTEGRAL_WHY


def test_json_non_finite_is_drift_not_a_crash(tmp_path):
    baseline, work = tree(tmp_path)
    patch_json(work, '"median_t": 3.486,', '"median_t": Infinity,')
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert repro.NOT_FINITE_WHY in json.dumps(receipt["artefacts"])


def test_csv_row_order_is_not_a_tolerance(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / "results" / "factor_stats.csv"
    lines = p.read_text().splitlines(keepends=True)
    lines[1], lines[2] = lines[2], lines[1]
    p.write_text("".join(lines))
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "row label" in json.dumps(receipt["artefacts"])


def test_csv_renamed_column_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, "nw_tstat", "newey_west_t")
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_csv_dropped_row_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / "results" / "factor_stats.csv"
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:3]) + "".join(lines[4:]))
    assert verdict_of(baseline, work)["verdict"] == "drift"


@pytest.mark.parametrize("old,new", [
    ("1_clear", "2_mixed"),            # an ordinal category the README groups by
    ("True", "False"),                 # a survivor flag
    ("Hartzmark and Salomon", "Someone else"),  # an attribution
])
def test_csv_text_and_boolean_cells_get_no_tolerance(tmp_path, old, new):
    baseline, work = tree(tmp_path)
    patch_csv_cell(work, old, new)
    assert verdict_of(baseline, work)["verdict"] == "drift", old


def test_two_empty_csvs_are_identical(tmp_path):
    baseline, work = tree(tmp_path)
    for root in (baseline, work):
        (root / "results" / "factor_stats.csv").write_text("")
    assert verdict_of(baseline, work)["verdict"] == "identical"


# ---- figures/ ---------------------------------------------------------------

def test_figure_with_same_geometry_and_new_bytes_is_allowed(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / "figures" / "fig6_post_publication_decay.png"
    p.write_bytes(p.read_bytes() + b"\x00")
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "within-tolerance"
    assert "renderer metadata" in _detail(receipt, "figures/fig6_post_publication_decay.png")


def test_figure_with_new_pixel_size_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / "figures" / "fig1_ordered_surface_3d.png"
    raw = bytearray(p.read_bytes())
    raw[16:20] = (1999).to_bytes(4, "big")  # IHDR width, committed is 2000
    p.write_bytes(bytes(raw))
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_a_figure_that_stops_being_a_png_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / "figures" / "fig1_ordered_surface_3d.png").write_bytes(b"not a png")
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_a_committed_artefact_the_rebuild_drops_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / "results" / "factor_stats.csv").unlink()
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "not regenerated" in json.dumps(receipt["artefacts"])


def test_an_artefact_only_the_rebuild_has_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / "results" / "surprise.json").write_text("{}\n")
    assert verdict_of(baseline, work)["verdict"] == "drift"


def test_a_snapshot_without_results_is_drift_not_a_vacuous_pass(tmp_path):
    baseline, work = tree(tmp_path)
    shutil.rmtree(baseline / "results")
    receipt = verdict_of(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "no results/ in the baseline snapshot" in json.dumps(receipt["artefacts"])


# ---- the CLI ---------------------------------------------------------------

def test_cli_exit_code_tracks_the_verdict(tmp_path):
    baseline, work = tree(tmp_path)
    assert repro.main(["--baseline", str(baseline), "--work", str(work)]) == 0
    patch_json(work, '"bh": 167,', '"bh": 166,')
    assert repro.main(["--baseline", str(baseline), "--work", str(work)]) == 1
    out = tmp_path / "receipt.json"
    repro.main(["--baseline", str(baseline), "--work", str(work), "--out", str(out)])
    assert json.loads(out.read_text())["verdict"] == "drift"


def test_pipeline_seconds_is_recorded_for_the_runtime_claim(tmp_path):
    """The README says the pipeline runs in about 5 seconds; the receipt is where
    that gets measured, so the field must survive from the CLI into the JSON."""
    baseline, work = tree(tmp_path)
    assert repro.build(baseline, work)["pipeline_seconds"] is None
    out = tmp_path / "receipt.json"
    repro.main(["--baseline", str(baseline), "--work", str(work), "--out", str(out),
                "--pipeline-seconds", "5.5"])
    assert json.loads(out.read_text())["pipeline_seconds"] == 5.5


def _detail(receipt: dict, path: str) -> str:
    return next(a["detail"] for a in receipt["artefacts"] if a["path"] == path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
