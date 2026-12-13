"""t14: the λ sweep (sweep_lambda.py). The end-to-end test needs pomdpsol and skips without it."""

import csv
import math
import os
import shutil

import pytest

import sweep_lambda


def _pomdpsol():
    for cand in (os.environ.get("POMDPSOL"), shutil.which("pomdpsol")):
        if cand and os.access(cand, os.X_OK):
            return cand
    pytest.skip("pomdpsol is not installed (see docs/explanations/t12_sarsop.md)")


def test_log_spaced_has_even_ratios_and_the_ends():
    lams = sweep_lambda.log_spaced(5, 5000, 8)
    assert len(lams) == 8
    assert lams[0] == pytest.approx(5) and lams[-1] == pytest.approx(5000)
    ratios = [b / a for a, b in zip(lams, lams[1:])]
    assert all(r == pytest.approx(10 ** (3 / 7)) for r in ratios)


def test_default_grid_meets_t14_0():
    # at least 8 distinct values (t14.0), the rounded log grid plus the default λ = 50
    assert len(set(sweep_lambda.LAMS)) >= 8
    assert 50 in sweep_lambda.LAMS
    for want, got in zip(sweep_lambda.log_spaced(5, 5000, 8), [l for l in sweep_lambda.LAMS if l != 50]):
        assert abs(math.log10(got / want)) < 0.025  # rounded to 2 significant digits


def test_lam_from_file_name():
    assert sweep_lambda._lam_of("lam5") == 5.0
    assert sweep_lambda._lam_of("lam1900") == 1900.0


def test_summary_only_with_nothing_to_read_fails_cleanly(tmp_path):
    assert sweep_lambda.main(["--mazes", "small/m5_a", "--summary-only", "--out", str(tmp_path)]) == 2


def test_sweep_solves_runs_summarizes_and_resumes(tmp_path, monkeypatch):
    solver = _pomdpsol()
    out = tmp_path / "t14"
    args = ["--mazes", "small/m5_a", "--lams", "5", "50", "--n-runs", "30", "--workers", "1",
            "--pomdpsol", solver, "--timeout", "60", "--out", str(out)]
    assert sweep_lambda.main(args) == 0
    for lam in ("5", "50"):
        assert (out / "sarsop" / f"small_m5_a_lam{lam}" / "solve.json").exists()
        assert (out / "small_m5_a" / f"lam{lam}.csv").exists()
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert [float(r["lam"]) for r in rows] == [5.0, 50.0]
    for r in rows:
        assert float(r["rel_gap"]) < 0.01
        assert float(r["score"]) == pytest.approx(-(float(r["T"]) + float(r["lam"]) * float(r["fail"])))
        assert float(r["lower"]) <= float(r["upper"])
    assert any(r["on_hull"] == "True" for r in rows)

    # a second run reuses every solve and every CSV
    def no_solve(*a, **k):
        raise AssertionError("solved again")
    monkeypatch.setattr(sweep_lambda.solve_sarsop, "solve", no_solve)
    monkeypatch.setattr(sweep_lambda, "run_and_write", no_solve)
    assert sweep_lambda.main(args) == 0
    assert sweep_lambda.main(["--mazes", "small/m5_a", "--summary-only", "--out", str(out)]) == 0
