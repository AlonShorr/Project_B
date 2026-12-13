"""Policy interface for headless episodes, plus two placeholder policies (t5).

A policy is created once per worker and reused across episodes:

    policy = make_policy("random", {"declare_after": 20})
    policy.reset(env_info, rng)          # start of every episode
    action = policy.act(obs, info)       # every step until the episode ends

``env_info`` is what the robot may know in advance: the map, the goal cells
and the noise model. ``rng`` is the policy's own generator, separate from the
environment's, so changing the policy never changes the start cells.

``info`` is filtered by the runner: only policies with ``privileged = True``
(oracles) see the true cell. Everything else gets the step index and the last
action. Observations (``obs``) come from the sensing model (t4); until then
they are None.

``episode_stats()`` returns optional per-episode metrics for the CSV
(``steps_to_loc``, ``final_P_goal``, ``n_fallbacks``); placeholders return {}.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

import numpy as np

from motion_model import DIR_DELTAS, MOVE_ACTIONS, Action, MotionParams, can_step
from sensing import SensingParams
from sim_config import check_bool, check_int

Cell = tuple[int, int]
CARDINAL_ACTIONS: tuple[Action, ...] = (Action.N, Action.E, Action.S, Action.W)


@dataclass(frozen=True)
class EnvInfo:
    """Static knowledge available to a policy at the start of an episode."""

    wall_map: np.ndarray
    goal_cells: frozenset[Cell]
    rows: int
    cols: int
    motion: MotionParams
    max_steps: int
    sensing: SensingParams | None = None   # None: the env gives no observations

    @classmethod
    def from_env(cls, env) -> "EnvInfo":
        return cls(
            wall_map=env.wall_map,
            goal_cells=env.goal_cells,
            rows=env.rows,
            cols=env.cols,
            motion=env.params,
            max_steps=env.max_steps,
            sensing=env.sensing,
        )


class Policy:
    """Base class. Subclasses set ``name`` and ``DEFAULTS`` and implement ``act``.

    ``DEFAULTS`` names the parameters and fills them in only when a policy is
    built directly in code. Experiments take every value from the config file
    (``policy.params.<name>`` in configs/default.yaml).
    """

    name: ClassVar[str] = ""
    DEFAULTS: ClassVar[dict[str, Any]] = {}
    privileged: ClassVar[bool] = False   # True: ``info`` includes the true cell

    def __init__(self, **params: Any):
        self.params = resolve_params(self.name, params, cls=type(self))
        self.env_info: EnvInfo | None = None
        self.rng: np.random.Generator | None = None

    def reset(self, env_info: EnvInfo, rng: np.random.Generator) -> None:
        self.env_info = env_info
        self.rng = rng

    def act(self, obs: Any, info: Mapping[str, Any]) -> Action:
        raise NotImplementedError

    def episode_stats(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_config(cls, params: Mapping[str, Any], cfg: Any = None) -> "Policy":
        """Build from the policy's own params; ``cfg`` (SimConfig) is there for
        policies that also read another config section (``projecta``)."""
        return cls(**dict(params))

    @classmethod
    def check_params(cls, params: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and type-convert params (defaults already filled in)."""
        return dict(params)


class RandomPolicy(Policy):
    """Uniformly random moves, then DECLARE after ``declare_after`` moves."""

    name = "random"
    DEFAULTS = {"declare_after": 20, "diagonal": True}

    @classmethod
    def check_params(cls, params):
        return {
            "declare_after": check_int(params["declare_after"], "declare_after", lo=0),
            "diagonal": check_bool(params["diagonal"], "diagonal"),
        }

    def reset(self, env_info, rng):
        super().reset(env_info, rng)
        self._moves = MOVE_ACTIONS if self.params["diagonal"] else CARDINAL_ACTIONS
        self._t = 0

    def act(self, obs, info):
        if self._t >= self.params["declare_after"]:
            return Action.DECLARE
        self._t += 1
        return self._moves[int(self.rng.integers(len(self._moves)))]


class OracleBFSPolicy(Policy):
    """Privileged reference baseline: knows its true cell, ignores motion noise.

    Distances to the goal set are a multi-source BFS over wall-respecting single
    steps (``can_step``, so diagonals follow the corner rule). Each step the
    policy takes the legal move that most reduces the distance (ties: first in
    N, NE, E, ... order), and declares once it is in a goal cell, so it never
    makes a wrong declaration.

    It is NOT an upper bound on performance. It plans as if every move went
    exactly one cell in the commanded direction, so drift and k = 2 still make
    it collide now and then (about 0.03% of episodes on medium/m10_a with the
    t1.3 defaults; about 31% with the old p_drift = 0.1). A noise-aware policy
    can do better on collisions; the exact floor is in defaults_analysis.py.
    """

    name = "oracle_bfs"
    DEFAULTS = {"diagonal": True}
    privileged = True

    @classmethod
    def check_params(cls, params):
        return {"diagonal": check_bool(params["diagonal"], "diagonal")}

    def __init__(self, **params):
        super().__init__(**params)
        self._cache_key: tuple | None = None
        self._dist: np.ndarray | None = None

    def reset(self, env_info, rng):
        super().reset(env_info, rng)
        self._moves = MOVE_ACTIONS if self.params["diagonal"] else CARDINAL_ACTIONS
        wall_map = np.ascontiguousarray(env_info.wall_map)
        key = (wall_map.shape, wall_map.tobytes(), env_info.goal_cells, self._moves)
        if key != self._cache_key:
            self._dist = bfs_distances(env_info.wall_map, env_info.goal_cells, self._moves)
            self._cache_key = key

    def act(self, obs, info):
        cell = info["cell"]
        if cell in self.env_info.goal_cells:
            return Action.DECLARE
        r, c = cell
        best, best_d = None, self._dist[r, c]
        for a in self._moves:
            if not can_step(self.env_info.wall_map, r, c, a):
                continue
            dr, dc = _delta(a)
            d = self._dist[r + dr, c + dc]
            if d < best_d:
                best, best_d = a, d
        if best is None:   # goal unreachable from here: give up
            return Action.DECLARE
        return best


def _delta(a: Action) -> tuple[int, int]:
    return DIR_DELTAS[int(a)]


def bfs_distances(wall_map: np.ndarray, goal_cells, moves=MOVE_ACTIONS) -> np.ndarray:
    """Number of single steps from every cell to the nearest goal (inf if unreachable).

    Wall checks are symmetric (an edge or a corner is open from both sides), so
    a BFS outward from the goals gives the distance *to* the goals.
    """
    rows, cols = wall_map.shape[:2]
    dist = np.full((rows, cols), np.inf)
    queue = deque()
    for r, c in goal_cells:
        dist[r, c] = 0
        queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for a in moves:
            if can_step(wall_map, r, c, a):
                dr, dc = _delta(a)
                nr, nc = r + dr, c + dc
                if dist[nr, nc] == np.inf:
                    dist[nr, nc] = dist[r, c] + 1
                    queue.append((nr, nc))
    return dist


class ProjectAPolicy(Policy):
    """Project A's heuristic on the Project B model (t7; see projecta.py).

    Greedy information-gain localization, BFS travel from the MAP cell, and
    DECLARE when the belief mass on the goal reaches ``tau_declare``. The
    thresholds come from the ``projecta`` config section, not from
    ``policy.params.projecta`` (which only holds ``diagonal``), so sweeps use
    ``--set projecta.tau_declare=0.99``. ``policy_params_json`` lists both.
    """

    name = "projecta"
    DEFAULTS = {"diagonal": True}

    @classmethod
    def check_params(cls, params):
        return {"diagonal": check_bool(params["diagonal"], "diagonal")}

    def __init__(self, thresholds: Any = None, **params):
        from projecta import ProjectAParams

        super().__init__(**params)
        if thresholds is None:
            # Loading default.yaml here would silently ignore the config the caller
            # loaded (review of PR #4, item 7), so the thresholds must be explicit.
            raise ValueError(
                "the projecta policy needs its thresholds: use make_policy(..., cfg=cfg) "
                "or ProjectAPolicy(thresholds=...)"
            )
        self.thresholds = ProjectAParams.from_mapping(thresholds)
        self.params = {**self.params, **self.thresholds.as_dict()}
        self._models: dict[tuple, Any] = {}
        self.agent = None

    @classmethod
    def from_config(cls, params, cfg=None):
        if cfg is None:
            raise ValueError("make_policy('projecta', ...) needs cfg= (the thresholds live in its projecta section)")
        return cls(thresholds=cfg.projecta, **dict(params))

    def reset(self, env_info, rng):
        from projecta import Model, ProjectAAgent

        super().reset(env_info, rng)
        if env_info.sensing is None:
            raise ValueError("the projecta policy needs observations: build the env with sensing")
        moves = MOVE_ACTIONS if self.params["diagonal"] else CARDINAL_ACTIONS
        wall_map = np.ascontiguousarray(env_info.wall_map)
        key = (wall_map.shape, wall_map.tobytes(), env_info.goal_cells, env_info.motion, env_info.sensing, moves)
        if key not in self._models:
            model = Model.build(wall_map, env_info.goal_cells, env_info.motion, env_info.sensing, moves)
            self._models[key] = ProjectAAgent(model, self.thresholds)
        self.agent = self._models[key]
        self.agent.reset()

    def act(self, obs, info):
        return self.agent.act(obs)

    def episode_stats(self):
        a = self.agent
        return {
            "steps_to_loc": a.steps_to_loc,
            "final_P_goal": round(a.p_goal, 6),
            "n_fallbacks": a.n_fallbacks,
            "n_forced": a.n_forced,
            "n_mode_switches": a.n_mode_switches,
            "n_sideways": a.n_sideways,
        }


class AlphaPolicy(Policy):
    """A solved POMDP policy: alpha vectors from an APPL/SARSOP ``.policy`` file (t13).

    ``pomdp_file`` is the file that was solved (written by ``build_pomdp.py``),
    ``policy_file`` the solver's output. The belief is updated with the model
    *in the .pomdp file* (the model the policy was solved for, §3.4), and the
    action is ``act[argmax_k Gamma_k . b]`` with ``b(init) = b(term) = 0``. The
    file starts in ``init``, whose free first step leads to b0; the robot
    starts right after it, from b0 corrected with the observation at reset. The sensing
    codes of the env are mapped to the file's observations through
    ``<pomdp_file>.obs.json``; a code the file does not have is impossible under
    the model and counts as a fallback, like any other impossible observation.

    ``reset`` checks that the env's maze (walls and goals) is the one the file
    was built for, so a policy can never run on the wrong maze.
    """

    name = "alpha"
    DEFAULTS = {"pomdp_file": None, "policy_file": None}

    @classmethod
    def check_params(cls, params):
        out = {}
        for key in ("pomdp_file", "policy_file"):
            v = params[key]
            if v is not None and (not isinstance(v, str) or not v):
                raise ValueError(f"{key} must be a path or null, got {v!r}")
            out[key] = v
        return out

    def __init__(self, **params):
        import json
        from pathlib import Path

        from pomdp_io import INIT, TERM, parse_cassandra, read_policy_xml

        super().__init__(**params)
        if self.params["pomdp_file"] is None or self.params["policy_file"] is None:
            raise ValueError("the alpha policy needs policy.params.alpha.pomdp_file and policy_file")
        pomdp_path = Path(self.params["pomdp_file"])
        model = parse_cassandra(pomdp_path)
        meta = json.loads(pomdp_path.with_suffix(".obs.json").read_text())
        if meta["observations"] != model.observations or meta["actions"] != [a.name for a in Action]:
            raise ValueError(f"{pomdp_path}: the .obs.json map does not match the .pomdp file")
        self.gamma, self.alpha_actions = read_policy_xml(self.params["policy_file"])
        n = len(model.states) - 2
        if model.states[n:] != [INIT, TERM]:
            raise ValueError(f"{pomdp_path}: expected the cells followed by {INIT} and {TERM}")
        if self.gamma.shape[1] != n + 2:
            raise ValueError(f"alpha vectors have length {self.gamma.shape[1]}, the POMDP has {n + 2} states")
        if self.alpha_actions.min() < 0 or self.alpha_actions.max() >= len(Action):
            raise ValueError("alpha vector action index out of range")
        self.maze_hash = meta["maze_hash"]
        self.obs_codes = np.asarray(meta["obs_codes"][:-1], dtype=np.int64)
        self.T = model.T[:len(MOVE_ACTIONS), :n, :n]
        self.C = model.T[:len(MOVE_ACTIONS), :n, n + 1]
        self.Z_file = model.O[0, :n, :-1]
        self.b0 = model.T[0, n, :n]                    # where init leads: the kidnapped start
        self.cell_gamma = self.gamma[:, :n]
        self.goal_mask = np.zeros(n, dtype=bool)
        cols = int(model.states[n - 1].split("_")[1]) + 1     # last cell is c<rows-1>_<cols-1>
        for r, c in meta["goal_cells"]:
            self.goal_mask[r * cols + c] = True
        self.filter = None
        self._filters: dict[tuple, Any] = {}
        self._last: Action | None = None

    def reset(self, env_info, rng):
        from belief import BayesFilter

        super().reset(env_info, rng)
        if env_info.sensing is None:
            raise ValueError("the alpha policy needs observations: build the env with sensing")
        if maze_content_hash(env_info.wall_map, env_info.goal_cells) != self.maze_hash:
            raise ValueError(f"{self.params['pomdp_file']} was built for another maze (or other goal cells)")
        key = (env_info.sensing.R,)
        if key not in self._filters:
            n_codes = (env_info.sensing.R + 2) ** 4
            if self.obs_codes.size and self.obs_codes.max() >= n_codes:
                raise ValueError("the POMDP file was built with a larger sensing range R")
            Z = np.zeros((self.Z_file.shape[0], n_codes))
            Z[:, self.obs_codes] = self.Z_file
            self._filters[key] = BayesFilter(self.T, self.C, Z)
        self.filter = self._filters[key]
        self._last = None

    def value(self, belief: np.ndarray) -> float:
        """max_k Gamma_k . b over the cells (b(init) = b(term) = 0): the policy's value estimate."""
        return float((self.cell_gamma @ belief).max())

    def act(self, obs, info):
        b = self.filter.reset(self.b0, obs) if self._last is None else self.filter.update(self._last, obs)
        k = int(np.argmax(self.cell_gamma @ b))
        self._last = Action(int(self.alpha_actions[k]))
        return self._last

    def episode_stats(self):
        b = self.filter.belief
        return {
            "final_P_goal": None if b is None else round(float(b[self.goal_mask].sum()), 6),
            "n_fallbacks": self.filter.n_fallbacks,
        }


def maze_content_hash(wall_map: np.ndarray, goal_cells) -> str:
    """Same recipe as ``runner.LoadedMaze.maze_hash`` (walls + goal cells)."""
    import hashlib
    import json

    wall_map = np.asarray(wall_map)
    h = hashlib.sha256()
    h.update(np.asarray(wall_map.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(wall_map != 0, dtype=np.uint8).tobytes())
    h.update(json.dumps(sorted((int(r), int(c)) for r, c in goal_cells)).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

POLICIES: dict[str, type[Policy]] = {
    RandomPolicy.name: RandomPolicy,
    OracleBFSPolicy.name: OracleBFSPolicy,
    ProjectAPolicy.name: ProjectAPolicy,
    AlphaPolicy.name: AlphaPolicy,
}
POLICY_NAMES: tuple[str, ...] = tuple(POLICIES)


def resolve_params(
    name: str,
    params: Mapping[str, Any],
    cls: type[Policy] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate parameters. Unknown names raise ValueError.

    ``strict=True`` (used for configs) also requires every parameter, so the
    values come from the YAML file only. Otherwise missing ones take the class
    ``DEFAULTS`` (convenient when a policy is built directly in code).
    """
    cls = cls or POLICIES.get(name)
    if cls is None:
        raise ValueError(f"unknown policy {name!r}; known: {', '.join(POLICY_NAMES)}")
    if not isinstance(params, Mapping):
        raise ValueError(f"parameters of {name!r} must be a mapping, got {params!r}")
    unknown = sorted(set(params) - set(cls.DEFAULTS))
    if unknown:
        raise ValueError(
            f"unknown parameter(s) {unknown} for policy {name!r}; "
            f"valid: {', '.join(sorted(cls.DEFAULTS)) or '(none)'}"
        )
    missing = sorted(set(cls.DEFAULTS) - set(params))
    if strict and missing:
        raise ValueError(f"missing parameter(s) {missing} for policy {name!r}")
    return cls.check_params({**cls.DEFAULTS, **params})


def make_policy(name: str, params: Mapping[str, Any] | None = None, cfg: Any = None) -> Policy:
    """Build a policy; pass the SimConfig as ``cfg`` so it can read other sections."""
    if name not in POLICIES:
        raise ValueError(f"unknown policy {name!r}; known: {', '.join(POLICY_NAMES)}")
    return POLICIES[name].from_config(params or {}, cfg)
