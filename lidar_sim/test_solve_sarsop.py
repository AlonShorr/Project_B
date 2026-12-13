"""t12: the SARSOP wrapper (solve_sarsop.py). The end-to-end tests need pomdpsol and skip without it."""

import json
import os
import shutil

import numpy as np
import pytest

import solve_sarsop
from policies import AlphaPolicy
from pomdp_io import parse_cassandra, read_policy_xml
from runner import resolve_maze
from sim_config import load_config

LOG = """
-------------------------------------------------------------------------------
 Time   |#Trial |#Backup |LBound    |UBound    |Precision  |#Alphas |#Beliefs
-------------------------------------------------------------------------------
 0.04    0       0        -49.95     -2.99573   46.9543     9        1
 0.06    10      50       -5.15703   -2.92398   2.23305     46       22
 0.37    57      327      -3.00447   -2.99527   0.0091936   233      109
-------------------------------------------------------------------------------

SARSOP finishing ...
  target precision reached
-------------------------------------------------------------------------------
 Time   |#Trial |#Backup |LBound    |UBound    |Precision  |#Alphas |#Beliefs
-------------------------------------------------------------------------------
 0.37    57      327      -3.00447   -2.99527   0.0091936   232      109
-------------------------------------------------------------------------------
"""


def _pomdpsol():
    for cand in (os.environ.get("POMDPSOL"), shutil.which("pomdpsol")):
        if cand and os.access(cand, os.X_OK):
            return cand
    pytest.skip("pomdpsol is not installed (see docs/explanations/t12_sarsop.md)")


def test_trace_reads_every_row_and_merges_the_final_repeat():
    rows = solve_sarsop.parse_trace(LOG)
    assert [r["backups"] for r in rows] == [0, 50, 327]
    assert rows[-1]["alphas"] == 232  # the summary row replaces the repeated last row
    assert rows[-1]["rel_gap"] == pytest.approx((-2.99527 + 3.00447) / 3.00447)


def test_relative_gap_is_a_fraction_of_the_value():
    assert solve_sarsop.rel_gap(-10.0, -9.9) == pytest.approx(0.01)


def test_missing_solver_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("POMDPSOL", str(tmp_path / "nope"))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="pomdpsol"):
        solve_sarsop.find_pomdpsol(None)


def test_run_folder_name():
    assert solve_sarsop.run_dir_name("small/m5_a", 50.0) == "small_m5_a_lam50"


@pytest.fixture(scope="module")
def solved_m5a(tmp_path_factory):
    solver = _pomdpsol()
    cfg = load_config(overrides=["maze.name=small/m5_a"])
    maze = resolve_maze(cfg)
    run, result = solve_sarsop.solve(cfg, maze, tmp_path_factory.mktemp("sarsop"), solver,
                                     precision=0.01, timeout_s=120)
    return cfg, maze, run, result


def test_sarsop_loads_and_solves_the_file(solved_m5a):
    """t10.2 (the file loads in the solver) and t12.0 (gap under 1%) on 5x5."""
    _, _, run, r = solved_m5a
    assert r.returncode == 0 and r.target_reached
    assert r.rel_gap < 0.01
    saved = json.loads((run / "solve.json").read_text())
    assert saved["states"] == 27 and saved["wall_s"] > 0
    assert (run / "trace.csv").read_text().count("\n") >= 3


def test_sarsop_policy_runs_and_its_value_matches_the_bounds(solved_m5a):
    cfg, maze, run, r = solved_m5a
    model = parse_cassandra((run / "model.pomdp").read_text())
    gamma_vecs, acts = read_policy_xml(run / "policy.policy")
    assert gamma_vecs.shape[1] == len(model.states)
    b_init = np.zeros(len(model.states))
    b_init[model.states.index("init")] = 1.0
    v_init = (gamma_vecs @ b_init).max()
    assert r.lower - 1e-6 <= v_init <= r.upper + 1e-6
    pol = AlphaPolicy(pomdp_file=str(run / "model.pomdp"), policy_file=str(run / "policy.policy"))
    assert pol.name == "alpha"
