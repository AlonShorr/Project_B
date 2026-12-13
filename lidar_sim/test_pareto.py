"""Tests for the Pareto analysis and the Project A sweep (t8)."""

import math

import numpy as np
import pytest

import pareto
import sweep_projecta


def test_wilson_matches_known_values():
    lo, hi = pareto.wilson_interval(0, 500)
    assert lo == 0.0 and hi == pytest.approx(0.00762, abs=1e-5)       # not zero, unlike the normal interval
    lo, hi = pareto.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    with pytest.raises(ValueError):
        pareto.wilson_interval(3, 2)


def test_wilson_covers_the_true_rate():
    rng = np.random.default_rng(1)
    p, n, hits = 0.02, 500, 0
    for _ in range(2000):
        lo, hi = pareto.wilson_interval(int(rng.binomial(n, p)), n)
        hits += lo <= p <= hi
    assert 0.93 <= hits / 2000 <= 0.98


def test_bootstrap_interval_contains_the_mean_and_is_seeded():
    x = np.random.default_rng(0).exponential(5.0, size=400)
    lo, hi = pareto.bootstrap_mean_ci(x)
    assert lo < x.mean() < hi
    assert (lo, hi) == pareto.bootstrap_mean_ci(x)
    se = x.std(ddof=1) / math.sqrt(x.size)
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_summarize_rows_counts_each_failure_kind():
    rows = ([{"T": 4, "outcome": "success", "maze": "m"}] * 7
            + [{"T": 2, "outcome": "collision", "maze": "m"}] * 2
            + [{"T": 9, "outcome": "wrong_declaration", "maze": "m"}])
    pt = pareto.summarize_rows(rows, label="x", params={"a": 1})
    assert (pt.n, pt.n_collision, pt.n_wrong, pt.n_timeout) == (10, 2, 1, 0)
    assert pt.fail == 0.3 and pt.T == pytest.approx(4.1) and pt.T_success == 4.0
    with pytest.raises(ValueError, match="several mazes"):
        pareto.summarize_rows(rows + [{"T": 1, "outcome": "success", "maze": "other"}])


def test_non_dominated_and_hull():
    pts = [(0.0, 10.0), (0.01, 6.0), (0.02, 5.8), (0.05, 3.0), (0.03, 7.0), (0.1, 3.0)]
    assert pareto.non_dominated(pts) == [True, True, True, True, False, False]
    # (0.02, 5.8) is non-dominated but above the segment from (0.01, 6) to (0.05, 3): not on the hull
    assert pareto.lower_hull(pts) == [True, True, False, True, False, False]


def test_hull_points_minimize_T_plus_lambda_fail():
    rng = np.random.default_rng(3)
    pts = [(float(f), float(t)) for f, t in zip(rng.uniform(0, 0.2, 40), rng.uniform(2, 20, 40))]
    hull = pareto.lower_hull(pts)
    for lam in np.geomspace(1, 5000, 30):
        best = min(range(len(pts)), key=lambda i: pts[i][1] + lam * pts[i][0])
        assert hull[best]


def test_grid_has_at_least_20_configs_with_distinct_ids():
    g = sweep_projecta.grid()
    assert len(g) >= 20
    assert len({sweep_projecta.config_id(c) for c in g}) == len(g)


def test_sweep_runs_writes_summary_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_projecta, "grid", lambda eps_col: [{"tau_declare": 0.9}, {"tau_declare": 0.99}])
    args = ["--mazes", "small/m5_a", "--n-runs", "20", "--workers", "1", "--out", str(tmp_path)]
    assert sweep_projecta.main(args) == 0
    rows = pareto.read_csv(tmp_path / "summary.csv")
    assert [r["label"] for r in rows] == ["tau_declare=0.9", "tau_declare=0.99"]
    assert all(r["maze"] == "small/m5_a" and r["n"] == "20" for r in rows)
    assert '"projecta.tau_declare": 0.99' in rows[1]["params"]
    csv_path = tmp_path / "small_m5_a" / "tau_declare=0.9.csv"
    mtime = csv_path.stat().st_mtime_ns
    assert sweep_projecta.main(args) == 0                       # second run reuses the CSVs
    assert csv_path.stat().st_mtime_ns == mtime
    assert sweep_projecta.main(args[:-2] + ["--summary-only", "--out", str(tmp_path)]) == 0
    assert len(pareto.read_csv(tmp_path / "summary.csv")) == 2


def test_eps_col_option_narrows_the_grid():
    g = sweep_projecta.grid([0.005])
    assert len(g) == len(sweep_projecta.TAU_DECLARE) + len(sweep_projecta.EXTRA)
    assert all(c.get("eps_col", 0.005) == 0.005 for c in g)


def test_plot_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    rows = [{"T": t, "outcome": o, "maze": "m"} for t, o in ((3, "success"), (4, "collision"))]
    pts = pareto.mark_frontier([pareto.summarize_rows(rows, "a"), pareto.summarize_rows(rows[:1], "b")])
    assert pareto.plot_pareto(pts, tmp_path / "p.png").stat().st_size > 0


def test_plot_leaves_off_points_above_max_fail(tmp_path):
    pytest.importorskip("matplotlib")
    rows = [{"T": t, "outcome": o, "maze": "m"} for t, o in ((3, "success"), (400, "timeout"))]
    pts = pareto.mark_frontier([pareto.summarize_rows(rows[1:], "stuck"), pareto.summarize_rows(rows[:1], "ok")])
    assert pareto.plot_pareto(pts, tmp_path / "p.png", max_fail=0.5).stat().st_size > 0
