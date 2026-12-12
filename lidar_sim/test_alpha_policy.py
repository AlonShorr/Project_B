"""Tests for the alpha-vector policy (t13) without a solver: QMDP vectors stand in for SARSOP's."""

import numpy as np
import pytest

import maze_bank
from build_pomdp import export
from motion_model import Action
from policies import AlphaPolicy, EnvInfo, make_policy, maze_content_hash
from pomdp_io import parse_cassandra, qmdp_alpha_vectors, read_policy_xml, write_policy_xml
from runner import LoadedMaze, make_grid_env, run_batch
from sim_config import load_config

SPARSE = """<?xml version="1.0" encoding="ISO-8859-1"?>
<Policy version="0.1" type="value" model="tiger.pomdp">
<AlphaVector vectorLength="3" numObsValue="1" numVectors="2">
<SparseVector action="2" obsValue="0"><Entry>0 -1.5</Entry><Entry>2 4</Entry></SparseVector>
<Vector action="0" obsValue="0">1 2 3 </Vector>
</AlphaVector>
</Policy>
"""


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """m5_a exported with the default config, plus a QMDP .policy for it."""
    d = tmp_path_factory.mktemp("alpha")
    cfg = load_config(overrides=["maze.name=small/m5_a"])
    maze = LoadedMaze.from_spec(maze_bank.load_maze("small/m5_a"), name="small/m5_a")
    _, pomdp_path, _ = export(cfg, maze, d / "m5_a.pomdp")
    model = parse_cassandra(pomdp_path)
    Q = qmdp_alpha_vectors(model)
    policy_path = d / "m5_a.policy"
    write_policy_xml(Q, range(len(model.actions)), policy_path, "m5_a.pomdp")
    over = [
        "maze.name=small/m5_a", "policy.name=alpha",
        f"policy.params.alpha.pomdp_file={pomdp_path}", f"policy.params.alpha.policy_file={policy_path}",
    ]
    return load_config(overrides=over), maze, model, Q


def test_policy_xml_round_trip(tmp_path):
    g = np.array([[1.0, -2.5, 1 / 3], [0.0, 7.0, -1e-9]])
    write_policy_xml(g, [8, 1], tmp_path / "p.policy")
    back, acts = read_policy_xml(tmp_path / "p.policy")
    assert np.array_equal(back, g) and list(acts) == [8, 1]


def test_sparse_and_dense_vectors_are_read(tmp_path):
    (tmp_path / "s.policy").write_text(SPARSE)
    g, acts = read_policy_xml(tmp_path / "s.policy")
    assert np.array_equal(g, [[-1.5, 0, 4], [1, 2, 3]]) and list(acts) == [2, 0]


def test_maze_hash_matches_the_runner():
    maze = LoadedMaze.from_spec(maze_bank.load_maze("small/m5_b"), name="small/m5_b")
    assert maze_content_hash(maze.wall_map, maze.goal_cells) == maze.maze_hash


def test_default_config_keeps_the_alpha_policy_unset():
    cfg = load_config()
    assert cfg.policy.params["alpha"] == {"pomdp_file": None, "policy_file": None}
    with pytest.raises(ValueError, match="pomdp_file and policy_file"):
        make_policy("alpha", cfg.policy.params["alpha"], cfg)


def test_qmdp_vectors_are_a_fixed_point(solved):
    _, _, model, Q = solved
    V = Q.max(axis=0)
    assert np.allclose(Q, model.R + model.discount * model.T @ V, atol=1e-6)
    assert V[-1] == 0.0                                      # ⊥ is worth nothing


def test_alpha_policy_runs_through_the_runner(solved):
    cfg, maze, model, Q = solved
    rows = run_batch(cfg.replace(["run.n_runs=200"]), maze, workers=1)
    outcomes = [r["outcome"] for r in rows]
    assert outcomes.count("success") >= 190, outcomes
    assert "timeout" not in outcomes
    # it only declares once the belief is on the goal (λ = 50 makes a wrong guess expensive)
    declared = [r for r in rows if r["outcome"] in ("success", "wrong_declaration")]
    assert min(r["final_P_goal"] for r in declared) > 0.9
    assert all(r["n_fallbacks"] == 0 for r in rows)
    assert {r["policy"] for r in rows} == {"alpha"}


def test_policy_acts_on_its_belief(solved):
    cfg, maze, model, Q = solved
    policy = make_policy("alpha", cfg.policy.selected_params, cfg)
    env = make_grid_env(cfg, maze)
    res = env.reset(3)
    policy.reset(EnvInfo.from_env(env), np.random.default_rng(0))
    a = policy.act(res.obs, {"step": 0})
    b = policy.filter.belief
    assert a == Action(int(np.argmax(Q[:, :-2] @ b)))       # one QMDP vector per action
    assert policy.value(b) == pytest.approx(float((Q[:, :-2] @ b).max()))


def test_policy_refuses_another_maze(solved):
    cfg, _, _, _ = solved
    policy = make_policy("alpha", cfg.policy.selected_params, cfg)
    other = LoadedMaze.from_spec(maze_bank.load_maze("small/m5_b"), name="small/m5_b")
    env = make_grid_env(cfg, other)
    with pytest.raises(ValueError, match="another maze"):
        policy.reset(EnvInfo.from_env(env), np.random.default_rng(0))


def test_vector_length_must_match_the_pomdp(solved, tmp_path):
    cfg, _, _, _ = solved
    bad = tmp_path / "bad.policy"
    write_policy_xml(np.zeros((1, 5)), [0], bad)
    params = {**cfg.policy.selected_params, "policy_file": str(bad)}
    with pytest.raises(ValueError, match="length"):
        make_policy("alpha", params, cfg)
