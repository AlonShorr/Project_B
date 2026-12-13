"""Tests for the POMDP export (t10.1): the file is the simulator's model, exactly."""

import io
import json

import numpy as np
import pytest

import maze_bank
from build_pomdp import export, main as build_main
from grid_env import GridEnv
from motion_model import NUM_MOVES, Action, MotionParams, build_transition_model, cell_index
from policies import EnvInfo, OracleBFSPolicy
from pomdp_io import INIT, O_TERM, TERM, build_pomdp, parse_cassandra, to_string, write_cassandra
from runner import LoadedMaze
from sensing import SensingParams, build_observation_model, encode_observation
from sim_config import ConfigError, load_config

SENSING = SensingParams(2, 0.05)
NOISY = MotionParams((0.1, 0.85, 0.05), 0.05, "collide")   # many collisions, so λ matters
LAM = 50.0

TIGER = """
# Cassandra's classic tiger problem, in the matrix forms solvers accept
discount: 0.95
values: reward
states: tiger-left tiger-right
actions: listen open-left open-right
observations: tiger-left tiger-right
start: uniform
T:listen
identity
T:open-left
uniform
T:open-right
uniform
O:listen
0.85 0.15
0.15 0.85
O:open-left
uniform
O:open-right
uniform
R:listen : * : * : * -1
R:open-left : tiger-left : * : * -100
R:open-left : tiger-right : * : * 10
R:open-right : tiger-left : * : * 10
R:open-right : tiger-right : * : * -100
"""


def _maze(name="small/m5_a"):
    spec = maze_bank.load_maze(name)
    return LoadedMaze.from_spec(spec, name=name)


@pytest.fixture(scope="module")
def m5():
    maze = _maze()
    return maze, build_pomdp(maze.wall_map, maze.goal_cells, NOISY, SENSING, lam=LAM)


def test_sizes_match_the_roadmap(m5):
    maze, exp = m5
    m = exp.model
    assert len(m.states) == maze.rows * maze.cols + 2 and m.states[-2:] == [INIT, TERM]
    assert m.actions == [a.name for a in Action] and len(m.actions) == 9
    assert m.observations[-1] == O_TERM
    assert len(m.observations) <= (SENSING.R + 2) ** 4 + 1


def test_transitions_are_the_simulator_matrices(m5):
    maze, exp = m5
    m, n = exp.model, maze.rows * maze.cols
    init, term = n, n + 1
    T, C = build_transition_model(maze.wall_map, NOISY)
    assert np.array_equal(m.T[:NUM_MOVES, :n, :n], T)
    assert np.array_equal(m.T[:NUM_MOVES, :n, term], C)       # collision -> ⊥
    assert np.all(m.T[Action.DECLARE, :n, term] == 1.0)       # DECLARE -> ⊥
    assert np.all(m.T[:, term, term] == 1.0)                  # ⊥ absorbing
    assert m.T[:, :, init].sum() == 0.0                       # nothing returns to init
    assert np.all(m.T[:, init, :n] == exp.b0)                 # init -> b0 under every action


def test_observations_drop_only_impossible_codes(m5):
    maze, exp = m5
    m, n = exp.model, maze.rows * maze.cols
    Z = build_observation_model(maze.wall_map, SENSING)
    dropped = np.setdiff1d(np.arange(Z.shape[1]), exp.obs_codes)
    assert Z[:, dropped].sum() == 0.0
    for a in range(NUM_MOVES):
        assert np.array_equal(m.O[a, :n, :-1], Z[:, exp.obs_codes])
    assert np.all(m.O[:, n + 1, -1] == 1.0) and m.O[:, :n, -1].sum() == 0.0
    # names follow the ray digits N, E, S, W; x = NONE
    code = encode_observation((2, SENSING.none, 0, 1), SENSING)
    if code in exp.obs_codes:
        assert m.observations[exp.obs_index(code)] == "o2x01"
    assert exp.obs_index(None) == len(m.observations) - 1


def test_every_simulated_observation_is_in_the_file(m5):
    maze, exp = m5
    env = GridEnv(maze.wall_map, maze.goal_cells, params=NOISY, sensing=SENSING, max_steps=50)
    rng = np.random.default_rng(0)
    for seed in range(100):
        res = env.reset(seed)
        while not env.done:
            exp.obs_index(res.obs)
            res = env.step(Action(int(rng.integers(NUM_MOVES))))


def test_rewards_and_start(m5):
    maze, exp = m5
    m, n = exp.model, maze.rows * maze.cols
    _, C = build_transition_model(maze.wall_map, NOISY)
    assert np.allclose(m.R[:NUM_MOVES, :n], -1.0 - LAM * C)
    goal = [cell_index(r, c, maze.cols) for r, c in maze.goal_cells]
    declare = m.R[Action.DECLARE, :n]
    assert np.all(declare[goal] == 0.0)
    assert np.all(np.delete(declare, goal) == -LAM)
    assert np.all(m.R[:, n:] == 0.0)                          # init and ⊥ cost nothing
    assert m.start[n] == 1.0                                  # start in init
    assert np.all(exp.b0[goal] == 0.0)
    assert np.allclose(np.delete(exp.b0, goal), 1.0 / (n - len(goal)))


def test_round_trip_through_the_file(m5):
    _, exp = m5
    m = exp.model
    back = parse_cassandra(to_string(m, ["a comment"]))
    assert (back.states, back.actions, back.observations) == (m.states, m.actions, m.observations)
    assert back.discount == m.discount and back.values == "reward"
    for name in ("T", "O", "R", "start"):
        assert np.array_equal(getattr(back, name), getattr(m, name)), name


def test_tiger_parses():
    m = parse_cassandra(TIGER)
    assert m.states == ["tiger-left", "tiger-right"] and m.discount == 0.95
    assert np.array_equal(m.T[0], np.eye(2)) and np.all(m.T[1] == 0.5)
    assert m.O[0, 0, 0] == 0.85 and m.O[0, 1, 0] == 0.15 and np.all(m.O[2] == 0.5)
    assert np.array_equal(m.R, [[-1, -1], [-100, 10], [10, -100]])
    assert np.array_equal(m.start, [0.5, 0.5])
    # and the writer's sparse form of it reads back the same
    again = parse_cassandra(to_string(m))
    for name in ("T", "O", "R", "start"):
        assert np.array_equal(getattr(again, name), getattr(m, name)), name


def test_counted_names_and_single_entries():
    text = """discount: 0.9
values: reward
states: 3
actions: 2
observations: 2
start: 1
T: * : * : 2 1.0
O: 0 : * : 0 1.0
O: 1 : * : 1 1.0
R: 1 : 0 : * : * 5
"""
    m = parse_cassandra(text)
    assert m.states == ["0", "1", "2"]
    assert np.array_equal(m.start, [0, 1, 0])
    assert np.all(m.T[:, :, 2] == 1.0) and m.R[1, 0] == 5.0


def test_parser_rejects_rows_that_do_not_sum_to_one():
    bad = TIGER.replace("0.85 0.15\n0.15 0.85", "0.85 0.10\n0.15 0.85")
    with pytest.raises(ValueError, match="sums to"):
        parse_cassandra(bad)


def test_value_of_a_fixed_policy_is_minus_T_plus_lambda_fail(m5):
    """V^π(init) of the file (γ = 1) equals -(E[T] + λ P(fail)) measured in GridEnv.

    π is the oracle BFS policy, which acts on the true cell, so its value can be
    computed exactly from the file's T and R; GridEnv runs the same policy.
    The free first step from init leads to b0, so V(init) = b0 . V(cells).
    """
    maze, exp = m5
    m, n = exp.model, maze.rows * maze.cols
    env = GridEnv(maze.wall_map, maze.goal_cells, params=NOISY, max_steps=10_000)
    oracle = OracleBFSPolicy(diagonal=True)
    oracle.reset(EnvInfo.from_env(env), np.random.default_rng(0))
    act = [int(oracle.act(None, {"cell": divmod(s, maze.cols)})) for s in range(n)]
    P = np.array([m.T[act[s], s, :n] for s in range(n)])
    r = np.array([m.R[act[s], s] for s in range(n)])
    V = np.linalg.solve(np.eye(n) - P, r)
    exact = float(exp.b0 @ V)
    assert np.all(m.R[:, n] == 0.0)

    scores = []
    for seed in range(4000):
        env.reset(seed)
        moves = 0
        while not env.done:
            a = oracle.act(None, {"cell": env.cell})
            moves += a is not Action.DECLARE
            res = env.step(a)
        scores.append(-(moves + LAM * env.log.failed))
    scores = np.asarray(scores)
    se = scores.std(ddof=1) / np.sqrt(scores.size)
    assert scores.mean() < -1.0 and np.mean([s < -LAM for s in scores]) > 0.05   # collisions do happen
    assert abs(scores.mean() - exact) < 4 * se, (scores.mean(), exact, se)


def test_lambda_must_be_non_negative(m5):
    maze, _ = m5
    with pytest.raises(ValueError, match="lambda"):
        build_pomdp(maze.wall_map, maze.goal_cells, NOISY, SENSING, lam=-1.0)


def test_pomdp_config_section():
    cfg = load_config()
    assert cfg.pomdp.lam == 50.0 and cfg.pomdp.gamma == 0.999
    assert cfg.config_hash("m") == load_config(overrides=["pomdp.lam=500"]).config_hash("m")
    with pytest.raises(ConfigError, match="gamma"):
        load_config(overrides=["pomdp.gamma=1.0"])
    with pytest.raises(ConfigError, match="lam"):
        load_config(overrides=["pomdp.lam=-5"])


def test_cli_writes_the_file_and_the_observation_map(tmp_path):
    out = tmp_path / "m5.pomdp"
    assert build_main(["--maze", "small/m5_a", "--set", "pomdp.lam=200", "--out", str(out)]) == 0
    m = parse_cassandra(out)
    assert m.discount == 0.999 and m.R[Action.DECLARE].min() == -200.0
    obs = json.loads(out.with_suffix(".obs.json").read_text())
    assert obs["observations"] == m.observations and obs["obs_codes"][-1] is None
    assert len(obs["obs_codes"]) == len(m.observations)


def test_export_uses_the_config(tmp_path):
    cfg = load_config(overrides=["maze.name=small/m5_b", "motion.wall_mode=stop"])
    maze = _maze("small/m5_b")
    exp, out, _ = export(cfg, maze, tmp_path / "x.pomdp")
    _, C = build_transition_model(maze.wall_map, cfg.to_motion_params())
    assert C.sum() == 0.0                       # wall_mode=stop never collides
    assert np.all(exp.model.T[:NUM_MOVES, :-1, -1] == 0.0)
    assert out.read_text().startswith("# Project B POMDP (t10), maze small/m5_b")
