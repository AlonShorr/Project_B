"""Tests for the ported Project A heuristic (roadmap task t7: t7.0, t7.1, t7.2).

Run from this directory:
    python -m pytest test_projecta.py -q
"""

import json

import numpy as np
import pytest

import maze_bank
from grid_env import GridEnv
from motion_model import DIR_DELTAS, Action, MotionParams, Outcome, cell_index
from policies import EnvInfo, ProjectAPolicy, make_policy
from projecta import (
    Mode,
    Model,
    ProjectAAgent,
    ProjectAParams,
    belief_entropy,
    dominant_modes,
    expected_posterior_entropy,
    is_localized,
    score_moves,
)
from runner import LoadedMaze, run_batch, summarize
from sensing import SensingParams, build_observation_model, noiseless_signatures
from sim_config import ConfigError, load_config

CFG = load_config()
PARAMS = ProjectAParams.from_mapping(CFG.projecta)
SMALL = maze_bank.list_mazes("small")


def _model(name="small/simple", motion=None, sensing=None):
    spec = maze_bank.load_maze(name)
    return Model.build(
        spec.wall_map,
        spec.goal_cells,
        motion or CFG.to_motion_params(),
        sensing or CFG.to_sensing_params(),
    )


# ---------------------------------------------------------------------------
# Information measures (Project A's active_localization._demo() checks)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 5, 25])
def test_entropy_of_k_equal_cells_is_ln_k(k):
    b = np.zeros(30)
    b[:k] = 1.0 / k
    assert belief_entropy(b) == pytest.approx(np.log(k))


def test_expected_posterior_entropy_matches_brute_force():
    rng = np.random.default_rng(0)
    Z = build_observation_model(maze_bank.load_maze("small/m5_a").wall_map, SensingParams(2, 0.1))
    b = rng.random(25)
    b[rng.random(25) < 0.4] = 0.0
    b /= b.sum()
    brute = 0.0
    for o in range(Z.shape[1]):
        joint = Z[:, o] * b
        p_o = joint.sum()
        if p_o > 0:
            brute += p_o * belief_entropy(joint)
    assert expected_posterior_entropy(b, Z) == pytest.approx(brute)


def test_positive_gain_from_uniform_belief():
    m = _model()
    b = np.full(m.rows * m.cols, 1.0 / (m.rows * m.cols))
    gains = [s.gain for s in score_moves(b, m.T, m.C, m.Z_used, m.moves)]
    assert max(gains) > 0.0


def test_two_mode_belief_gets_resolved():
    """Two distant cells that look the same: one safe move tells them apart (gain = ln 2).

    Checked for every distant look-alike pair in every 5x5 maze, so the test
    cannot pass without asserting anything (review of PR #4, item 8).
    """
    det = MotionParams.deterministic()
    clean = SensingParams(2, 0.0)
    n_pairs = 0
    for name in SMALL:
        m = _model(name, det, clean)
        sig = noiseless_signatures(m.wall_map, 2)
        pairs = [
            (i, j) for i in range(sig.size) for j in range(i + 1, sig.size)
            if sig[i] == sig[j] and max(abs(i // m.cols - j // m.cols), abs(i % m.cols - j % m.cols)) >= 2
        ]
        for i, j in pairs:
            b = np.zeros(sig.size)
            b[[i, j]] = 0.5
            assert not is_localized(b, m.rows, m.cols, PARAMS)
            safe = [s for s in score_moves(b, m.T, m.C, m.Z_used, m.moves) if s.risk == 0.0]
            assert safe, (name, i, j)
            assert max(s.gain for s in safe) == pytest.approx(np.log(2)), (name, i, j)
            n_pairs += 1
    assert n_pairs > 0


# ---------------------------------------------------------------------------
# Switching rule (t1.2) and parameters (t7.0)
# ---------------------------------------------------------------------------

def test_dominant_modes_ignore_adjacent_rival():
    b = np.zeros(25)
    b[cell_index(2, 2, 5)] = 0.5
    b[cell_index(2, 3, 5)] = 0.45   # Chebyshev distance 1: not a rival
    b[cell_index(0, 0, 5)] = 0.05
    peak, p_max, p_far = dominant_modes(b, 5, 5, sep_min=2)
    assert peak == cell_index(2, 2, 5) and p_max == 0.5 and p_far == 0.05
    assert is_localized(b, 5, 5, PARAMS)


def test_distant_rival_blocks_localization():
    b = np.zeros(25)
    b[cell_index(0, 0, 5)] = 0.5
    b[cell_index(4, 4, 5)] = 0.4
    b[cell_index(2, 2, 5)] = 0.1
    assert not is_localized(b, 5, 5, PARAMS)


def test_thresholds_are_config_parameters():
    """t7.0: switching criterion and declaration threshold come from the config."""
    names = {"tau_loc", "rho_amb", "tau_lost", "sep_min", "tau_declare", "eps_col", "move_cost"}
    assert names == set(PARAMS.as_dict())
    cfg = CFG.replace(["policy.name=projecta", "projecta.tau_declare=0.99", "projecta.tau_loc=0.4"])
    policy = make_policy(cfg.policy.name, cfg.policy.selected_params, cfg=cfg)
    assert policy.thresholds.tau_declare == 0.99 and policy.thresholds.tau_loc == 0.4
    maze = LoadedMaze.from_spec(maze_bank.load_maze("small/simple"))
    row = run_batch(cfg.replace(["run.n_runs=1"]), maze)[0]
    assert json.loads(row["policy_params_json"])["tau_declare"] == 0.99
    assert row["projecta.tau_declare"] == 0.99


def test_hysteresis_is_enforced():
    with pytest.raises(ValueError):
        ProjectAParams.from_mapping({**PARAMS.as_dict(), "tau_lost": 0.3})
    with pytest.raises(ConfigError):
        CFG.replace(["projecta.tau_lost=0.3"])


def test_needs_sensing():
    spec = maze_bank.load_maze("small/simple")
    env = GridEnv(spec.wall_map, spec.goal_cells, params=CFG.to_motion_params())
    with pytest.raises(ValueError, match="sensing"):
        ProjectAPolicy(thresholds=PARAMS).reset(EnvInfo.from_env(env), np.random.default_rng(0))


def test_thresholds_must_be_explicit():
    """Review of PR #4, item 7: no silent fallback to default.yaml."""
    with pytest.raises(ValueError, match="cfg"):
        make_policy("projecta")
    with pytest.raises(ValueError, match="thresholds"):
        ProjectAPolicy()


@pytest.mark.parametrize("override", ["sensing.rays=8", "sensing.miss_mode=first_only", "sensing.p_miss=1.0"])
def test_config_rejects_sensing_values_sensing_py_cannot_run(override):
    """Review of PR #4, items 3 and 4: fail at load time, not in every run."""
    with pytest.raises(ConfigError):
        CFG.replace([override])


# ---------------------------------------------------------------------------
# Behaviour on episodes
# ---------------------------------------------------------------------------

def _episodes(name, n, sensing=None):
    spec = maze_bank.load_maze(name)
    env = GridEnv(spec.wall_map, spec.goal_cells, params=CFG.to_motion_params(),
                  max_steps=CFG.episode.max_steps, sensing=sensing or CFG.to_sensing_params())
    policy = ProjectAPolicy(thresholds=PARAMS)
    for seed in range(n):
        res = env.reset(seed)
        policy.reset(EnvInfo.from_env(env), np.random.default_rng(seed))
        while not env.done:
            forced = policy.agent.n_forced
            a = policy.act(res.obs, {})
            agent = policy.agent
            if a is Action.DECLARE:
                assert agent.p_goal >= PARAMS.tau_declare
            elif agent.n_forced == forced:
                # the eps_col gate: an unforced move is never riskier than eps_col
                assert float(agent.belief @ agent.model.C[a]) <= PARAMS.eps_col + 1e-12
            res = env.step(a)
        yield env.log, policy.agent


def test_never_declares_below_tau_declare_and_respects_gate():
    for log, agent in _episodes("small/m5_c", 100):
        if log.outcome in (Outcome.SUCCESS, Outcome.WRONG_DECLARATION):
            assert agent.p_goal >= PARAMS.tau_declare
        assert agent.n_fallbacks == 0          # the model matches GridEnv exactly


def test_true_cell_keeps_positive_belief():
    for log, agent in _episodes("small/m5_b", 50):
        if log.outcome is Outcome.SUCCESS:
            r, c = log.final_cell
            assert agent.belief[cell_index(r, c, 5)] > 0.0


@pytest.mark.parametrize("name", SMALL)
def test_success_rate_on_5x5(name):
    """t7.1: at least 90% success on a 5x5 maze with the default parameters (500 seeds)."""
    cfg = CFG.replace(["policy.name=projecta", "run.n_runs=500", "run.seed0=0"])
    s = summarize(run_batch(cfg, LoadedMaze.from_spec(maze_bank.load_maze(name))))
    assert s["outcomes"]["success"] / s["n"] >= 0.90, s


def test_runs_on_every_maze_through_the_runner():
    """t7.2: the same config runs on every maze in the bank, only maze.name changes."""
    for name in maze_bank.list_mazes():
        cfg = CFG.replace(["policy.name=projecta", "run.n_runs=3", f"maze.name={name}"])
        rows = run_batch(cfg)
        assert len(rows) == 3
        assert all(r["outcome"] != Outcome.RUNNING.value for r in rows)
        assert all(r["final_P_goal"] is not None and r["n_fallbacks"] == 0 for r in rows)


# ---------------------------------------------------------------------------
# Review of PR #4: sideways loop (t7.3), goal holding, statistics
# ---------------------------------------------------------------------------

def _corridor_model():
    """3x5 open maze, goal (0, 1), a wall above (2, 3).

    X = (2, 1) and Y = (2, 3) are both two steps from the goal. From Y every
    move with a northward part hits the wall, so with b = 0.7 X + 0.3 Y every
    distance-reducing move from the MAP cell X has risk 0.3 > eps_col, and only
    the sideways moves E and W along the bottom row are safe.
    """
    from motion_model import WALL_UP, open_wall_map, set_wall

    wall_map = open_wall_map(3, 5)
    set_wall(wall_map, 2, 3, WALL_UP)
    return Model.build(wall_map, [(0, 1)], MotionParams.deterministic(), SensingParams(2, 0.0))


def _set_belief(agent, cells):
    b = np.zeros(agent.model.rows * agent.model.cols)
    for (r, c), p in cells.items():
        b[cell_index(r, c, agent.model.cols)] = p
    agent.filter.belief = b


def test_sideways_travel_never_reenters_a_plateau_cell():
    """t7.3: the robot cannot go A, B, A, B, ... between equal-distance cells.

    Start with b = 0.7 X + 0.3 Y: the downhill moves are too risky and only E/W
    are safe. Then keep only E/W as the safe set at every step, as when the
    belief barely changes (the review's scenario). The bottom-row cells (2, 0),
    (2, 1) and (2, 2) are all two steps from the goal, so every travel move is
    sideways. Before the fix the robot went back and forth until TIMEOUT.
    """
    m = _corridor_model()
    agent = ProjectAAgent(m, PARAMS)
    agent.mode = Mode.TRAVELING
    x = (2, 1)
    _set_belief(agent, {x: 0.7, (2, 3): 0.3})
    scores = score_moves(agent.belief, m.T, m.C, m.Z_used, m.moves)
    assert {s.action for s in scores if s.risk <= PARAMS.eps_col} == {Action.E, Action.W}
    visited = [x]
    for _ in range(10):
        _set_belief(agent, {x: 1.0})
        scores = score_moves(agent.belief, m.T, m.C, m.Z_used, m.moves)
        safe = [s for s in scores if s.action in (Action.E, Action.W)]
        a = agent._travel(safe)
        if a is None:          # plateau used up: _decide localizes instead
            break
        dr, dc = DIR_DELTAS[int(a)]
        x = (x[0] + dr, x[1] + dc)
        assert x not in visited, f"re-entered {x} after {visited}"
        visited.append(x)
    else:
        pytest.fail(f"still travelling sideways after 10 moves: {visited}")
    assert agent.n_sideways == len(visited) - 1 >= 1


def test_on_goal_map_cell_robot_stays_next_to_the_goal():
    """Review item 2: with b(G) < tau_declare on the goal, don't wander off."""
    from motion_model import open_wall_map

    m = Model.build(open_wall_map(5, 5), [(2, 2)], MotionParams.deterministic(), SensingParams(2, 0.0))
    agent = ProjectAAgent(m, PARAMS)
    agent.mode = Mode.TRAVELING
    _set_belief(agent, {(2, 2): 0.6, (0, 0): 0.4})
    scores = score_moves(agent.belief, m.T, m.C, m.Z_used, m.moves)
    safe = [s for s in scores if s.risk <= PARAMS.eps_col]
    a = agent._travel(safe)
    assert a is not None
    dr, dc = DIR_DELTAS[int(a)]
    assert m.dist[2 + dr, 2 + dc] <= 1.0


def test_policy_stats_reach_the_csv_row():
    """Review items 5 and 6: steps_to_loc is set and the counters are exported."""
    cfg = CFG.replace(["policy.name=projecta", "run.n_runs=20", "maze.name=small/m5_c"])
    rows = run_batch(cfg)
    for key in ("n_forced", "n_mode_switches", "n_sideways"):
        assert all(isinstance(r[key], int) for r in rows), key
    declared = [r for r in rows if r["outcome"] in ("success", "wrong_declaration")]
    assert declared and all(r["steps_to_loc"] is not None for r in declared)
