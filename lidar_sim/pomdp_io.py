"""Export the Project B model as a Cassandra .pomdp file, and read one back (t10.1).

The POMDP is the one written in ROADMAP_TECHNICAL.md §3 and in
docs/formalization/pomdp.md (t10.0). It is built from the same matrices the
simulator samples from and the Bayes filter uses (``motion_model.T, C`` and
``sensing.Z``), so the solver, GridEnv and the belief agree by construction:

    states        every cell of the maze, plus ``init`` and ``term`` (the absorbing ⊥)
    actions       N NE E SE S SW W NW DECLARE  (motion_model.Action order)
    observations  the sensing codes that can occur in this maze, plus ``o_term``
    T(s'|s,a)     move:    T[a, s, s'] to a cell, C[a, s] to ⊥ (collision ends the run)
                  DECLARE: ⊥ with probability 1;  ⊥ -> ⊥ under every action
                  init:    to b0 under every action (the kidnapping, see below)
    O(o|a,s')     Z[s', o] after arriving in a cell;  o_term in ⊥
    R(s,a)        move:    -step_cost - λ C[a, s]     (expected collision penalty)
                  DECLARE: -declare_cost, and -λ more when s is not a goal cell
                  init, ⊥: 0
    start         init with probability 1

Why ``init``: GridEnv gives an observation at reset, before the first action
(D7), but in Cassandra's format observations only follow actions. So the
file starts in ``init``, and the first action, whatever it is, costs nothing
and "kidnaps" the robot to a cell drawn from b0 (uniform over the non-goal
cells, D10), where it observes ``Z[s', o]``. After that step the solver's
belief is exactly the one the robot has after reset, b0 corrected with the
first observation, so the beliefs SARSOP explores are the ones the robot
reaches. The extra step only multiplies every value by γ.

so ``V^π(init) = -(E[T] + λ P(fail))`` up to discounting (γ < 1 is a solver
requirement; γ = 0.999 by default, see the ``pomdp`` config section).

Only the observation codes with ``max_s Z[s, o] > 0`` are written (the others
can never be seen, so dropping them is lossless; with R = 2 a 5x5 maze keeps a
few dozen of the 256 codes). ``PomdpExport.obs_codes`` maps the file's
observation index back to the sensing code, which is what an alpha-vector
policy needs to read the env's observations (t13).

``parse_cassandra`` reads the subset of the format that solvers accept and the
classic example files use (named or counted states/actions/observations,
``start:`` as a vector, ``uniform`` or a single state, and T/O/R entries with
``*`` wildcards in the single-entry, row and matrix forms, including
``identity`` and ``uniform``). It exists to check the export with a round trip
(``test_pomdp_io.py``), not to replace the solver's own parser.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence, TextIO

import numpy as np

from motion_model import NUM_MOVES, Action, MotionParams, build_transition_model, cell_index
from sensing import SensingParams, build_observation_model, decode_observation

Cell = tuple[int, int]
INIT = "init"
TERM = "term"
O_TERM = "o_term"


# --------------------------------------------------------------------------
# The model as arrays
# --------------------------------------------------------------------------

@dataclass
class PomdpModel:
    """A finite POMDP as dense arrays (the form both the writer and the parser use).

    T[a, s, s'] = P(s' | s, a)       shape (A, S, S)
    O[a, s', o] = P(o | a, s')       shape (A, S, O)
    R[a, s]     = expected reward    shape (A, S)
    start[s]    = b0(s)              shape (S,)
    """

    states: list[str]
    actions: list[str]
    observations: list[str]
    T: np.ndarray
    O: np.ndarray
    R: np.ndarray
    start: np.ndarray
    discount: float
    values: str = "reward"

    def check(self, atol: float = 1e-9) -> None:
        """Raise ValueError unless every T and O row and the start vector sum to 1."""
        S, A, n_obs = len(self.states), len(self.actions), len(self.observations)
        if self.T.shape != (A, S, S) or self.O.shape != (A, S, n_obs) or self.R.shape != (A, S):
            raise ValueError(f"shapes T{self.T.shape} O{self.O.shape} R{self.R.shape} vs A={A} S={S} O={n_obs}")
        for name, arr in (("T", self.T), ("O", self.O)):
            if (arr < -atol).any():
                raise ValueError(f"{name} has negative entries")
            bad = np.argwhere(np.abs(arr.sum(axis=-1) - 1.0) > atol)
            if bad.size:
                a, s = bad[0]
                raise ValueError(f"{name}[{self.actions[a]}, {self.states[s]}] sums to {arr[a, s].sum()}")
        if abs(self.start.sum() - 1.0) > atol or (self.start < -atol).any():
            raise ValueError("start is not a probability vector")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError(f"discount must be in (0, 1], got {self.discount}")


@dataclass
class PomdpExport:
    """The exported POMDP plus what is needed to map it back to the simulator."""

    model: PomdpModel
    rows: int
    cols: int
    goal_cells: frozenset[Cell]
    obs_codes: np.ndarray            # file observation index -> sensing code (o_term not included)
    lam: float
    sensing: SensingParams
    motion: MotionParams
    meta: dict = field(default_factory=dict)

    @property
    def init(self) -> int:
        return len(self.model.states) - 2

    @property
    def term(self) -> int:
        return len(self.model.states) - 1

    @property
    def b0(self) -> np.ndarray:
        """The kidnapped-start belief over the cells (where ``init`` leads)."""
        return self.model.T[0, self.init, : self.init].copy()

    @property
    def o_term(self) -> int:
        return len(self.model.observations) - 1

    def obs_index(self, code: int | None) -> int:
        """File observation index of a sensing code (None means the run ended: o_term)."""
        if code is None:
            return self.o_term
        hit = np.flatnonzero(self.obs_codes == code)
        if hit.size == 0:
            raise KeyError(f"observation code {code} cannot occur in this maze")
        return int(hit[0])


def state_name(r: int, c: int) -> str:
    return f"c{r}_{c}"


def obs_name(code: int, sensing: SensingParams) -> str:
    """``o`` + one character per ray (N, E, S, W): the wall distance, or ``x`` for NONE."""
    digits = decode_observation(code, sensing)
    return "o" + "".join("x" if d == sensing.none else str(d) for d in digits)


def build_pomdp(
    wall_map: np.ndarray,
    goal_cells: Iterable[Cell],
    motion: MotionParams,
    sensing: SensingParams,
    lam: float,
    gamma: float = 0.999,
    step_cost: float = 1.0,
    declare_cost: float = 0.0,
) -> PomdpExport:
    """Build the Project B POMDP for one maze (ROADMAP_TECHNICAL.md §3, D1–D10)."""
    if lam < 0.0:
        raise ValueError(f"lambda must be >= 0, got {lam}")
    wall_map = np.asarray(wall_map)
    rows, cols = wall_map.shape[:2]
    goals = frozenset((int(r), int(c)) for r, c in goal_cells)
    if not goals:
        raise ValueError("the maze needs at least one goal cell")
    n = rows * cols
    Tm, C = build_transition_model(wall_map, motion)        # (8, n, n), (8, n)
    Z = build_observation_model(wall_map, sensing)          # (n, |O|)
    codes = np.flatnonzero(Z.max(axis=0) > 0.0)              # lossless: drop impossible codes
    Zc = Z[:, codes]

    S, A, n_obs = n + 2, NUM_MOVES + 1, codes.size + 1
    init, term, o_term, declare = n, n + 1, codes.size, int(Action.DECLARE)
    goal_mask = np.zeros(n, dtype=bool)
    for r, c in goals:
        goal_mask[cell_index(r, c, cols)] = True

    T = np.zeros((A, S, S))
    T[:NUM_MOVES, :n, :n] = Tm
    T[:NUM_MOVES, :n, term] = C
    T[declare, :n, term] = 1.0
    T[:, term, term] = 1.0
    b0 = np.zeros(n)
    b0[~goal_mask] = 1.0 / int((~goal_mask).sum())
    T[:, init, :n] = b0

    O = np.zeros((A, S, n_obs))
    O[:, :n, :o_term] = Zc[None, :, :]
    O[:, term, o_term] = 1.0
    O[:, init, o_term] = 1.0      # nothing ever arrives in init; any distribution will do
    # DECLARE never lands in a cell, so its rows for cells are unreachable;
    # they still need to be distributions, and the move rows are the natural choice.

    R = np.zeros((A, S))
    R[:NUM_MOVES, :n] = -step_cost - lam * C
    R[declare, :n] = -declare_cost - lam * (~goal_mask)

    start = np.zeros(S)
    start[init] = 1.0

    model = PomdpModel(
        states=[state_name(*divmod(s, cols)) for s in range(n)] + [INIT, TERM],
        actions=[a.name for a in Action],
        observations=[obs_name(int(o), sensing) for o in codes] + [O_TERM],
        T=T, O=O, R=R, start=start, discount=float(gamma),
    )
    model.check()
    return PomdpExport(
        model=model, rows=rows, cols=cols, goal_cells=goals, obs_codes=codes.astype(np.int64),
        lam=float(lam), sensing=sensing, motion=motion,
        meta={"step_cost": step_cost, "declare_cost": declare_cost},
    )


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def _fmt(x: float) -> str:
    """Shortest text that reads back as the same double (``1``, ``-51``, ``0.9499``)."""
    return repr(float(x)).removesuffix(".0")


def write_cassandra(model: PomdpModel, out: str | Path | TextIO, comments: Iterable[str] = ()) -> None:
    """Write ``model`` in Cassandra's .pomdp format, with sparse T, O and R entries.

    Rows that are the same for every action are written once with ``*``, which
    keeps the 5x5 file small (most O rows do not depend on the action).
    """
    model.check()
    own = not hasattr(out, "write")
    f = open(out, "w", encoding="ascii", newline="\n") if own else out
    try:
        for line in comments:
            f.write(f"# {line}\n")
        f.write(f"discount: {model.discount!r}\n")
        f.write(f"values: {model.values}\n")
        f.write("states: " + " ".join(model.states) + "\n")
        f.write("actions: " + " ".join(model.actions) + "\n")
        f.write("observations: " + " ".join(model.observations) + "\n")
        f.write("start: " + " ".join(_fmt(p) for p in model.start) + "\n\n")

        acts, sts, obs = model.actions, model.states, model.observations
        for s in range(len(sts)):
            same = all(np.array_equal(model.T[0, s], model.T[a, s]) for a in range(len(acts)))
            for a in ([None] if same else range(len(acts))):
                row = model.T[0 if a is None else a, s]
                name = "*" if a is None else acts[a]
                for s2 in np.flatnonzero(row):
                    f.write(f"T: {name} : {sts[s]} : {sts[s2]} {_fmt(row[s2])}\n")
        f.write("\n")
        for s2 in range(len(sts)):
            same = all(np.array_equal(model.O[0, s2], model.O[a, s2]) for a in range(len(acts)))
            for a in ([None] if same else range(len(acts))):
                row = model.O[0 if a is None else a, s2]
                name = "*" if a is None else acts[a]
                for o in np.flatnonzero(row):
                    f.write(f"O: {name} : {sts[s2]} : {obs[o]} {_fmt(row[o])}\n")
        f.write("\n")
        for a in range(len(acts)):
            for s in np.flatnonzero(model.R[a]):
                f.write(f"R: {acts[a]} : {sts[s]} : * : * {_fmt(model.R[a, s])}\n")
    finally:
        if own:
            f.close()


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_HEADER = ("discount", "values", "states", "actions", "observations", "start")


def _tokens(text: str) -> list[str]:
    """Split into tokens, with ``:`` as its own token and comments removed."""
    text = re.sub(r"#[^\n]*", " ", text)
    return text.replace(":", " : ").split()


def _names(spec: list[str], kind: str) -> list[str]:
    if len(spec) == 1 and spec[0].isdigit():
        return [str(i) for i in range(int(spec[0]))]
    if not spec:
        raise ValueError(f"no {kind} given")
    return spec


def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def parse_cassandra(source: str | Path | TextIO) -> PomdpModel:
    """Parse a .pomdp file (see the module docstring for the supported subset)."""
    if hasattr(source, "read"):
        text = source.read()
    else:
        p = Path(source)
        text = p.read_text() if ("\n" not in str(source) and p.exists()) else str(source)
    tok = _tokens(text)
    i = 0
    header: dict[str, list[str]] = {}

    # -- preamble ------------------------------------------------------------
    while i < len(tok) and tok[i] in _HEADER:
        key = tok[i]
        if i + 1 >= len(tok) or tok[i + 1] != ":":
            raise ValueError(f"expected ':' after {key}")
        i += 2
        vals = []
        # a value list ends at the next "<keyword> :" (names like E or T are allowed)
        while i < len(tok) and not (tok[i] in ("T", "O", "R") + _HEADER
                                    and i + 1 < len(tok) and tok[i + 1] == ":"):
            vals.append(tok[i])
            i += 1
        # "start: include/exclude" forms are not used here
        header[key] = vals
    for key in ("discount", "states", "actions", "observations"):
        if key not in header:
            raise ValueError(f"missing '{key}:' in the preamble")
    states = _names(header["states"], "states")
    actions = _names(header["actions"], "actions")
    observations = _names(header["observations"], "observations")
    S, A, n_obs = len(states), len(actions), len(observations)
    idx = {"s": {n: k for k, n in enumerate(states)},
           "a": {n: k for k, n in enumerate(actions)},
           "o": {n: k for k, n in enumerate(observations)}}

    if "start" not in header or header["start"] == ["uniform"]:
        start = np.full(S, 1.0 / S)
    elif all(_is_number(t) for t in header["start"]) and len(header["start"]) == S:
        start = np.array([float(t) for t in header["start"]])
    elif len(header["start"]) == 1 and header["start"][0] in idx["s"]:
        start = np.zeros(S)
        start[idx["s"][header["start"][0]]] = 1.0
    else:
        raise ValueError(f"unsupported start: {' '.join(header['start'])}")

    T = np.zeros((A, S, S))
    O = np.zeros((A, S, n_obs))
    R = np.zeros((A, S))

    def sel(name: str, kind: str) -> list[int]:
        table = idx[kind]
        if name == "*":
            return list(table.values())
        if name in table:
            return [table[name]]
        if name.isdigit() and int(name) < len(table):
            return [int(name)]
        raise ValueError(f"unknown {kind} {name!r}")

    def numbers(count: int) -> np.ndarray:
        nonlocal i
        out = []
        while len(out) < count:
            if i >= len(tok) or not _is_number(tok[i]):
                raise ValueError(f"expected {count} numbers, got {len(out)} near token {i}")
            out.append(float(tok[i]))
            i += 1
        return np.array(out)

    def fields_until_value(max_fields: int) -> list[str]:
        """Read ``x : y : z ...`` up to max_fields names; stops before the value(s)."""
        nonlocal i
        names = [tok[i]]
        i += 1
        while len(names) < max_fields and i < len(tok) and tok[i] == ":":
            names.append(tok[i + 1])
            i += 2
        return names

    # -- entries -------------------------------------------------------------
    while i < len(tok):
        kind = tok[i]
        if kind not in ("T", "O", "R") or i + 1 >= len(tok) or tok[i + 1] != ":":
            raise ValueError(f"unexpected token {tok[i]!r}")
        i += 2
        if kind in ("T", "O"):
            arr, second = (T, "s") if kind == "T" else (O, "o")
            width = S if kind == "T" else n_obs
            f = fields_until_value(3)
            a_ids = sel(f[0], "a")
            if len(f) == 3:
                s_ids, t_ids = sel(f[1], "s"), sel(f[2], second)
                v = numbers(1)[0]
                for a in a_ids:
                    for s in s_ids:
                        for t in t_ids:
                            arr[a, s, t] = v
            elif len(f) == 2:
                s_ids = sel(f[1], "s")
                if tok[i] == "uniform":
                    row = np.full(width, 1.0 / width)
                    i += 1
                else:
                    row = numbers(width)
                for a in a_ids:
                    for s in s_ids:
                        arr[a, s] = row
            else:
                if tok[i] == "identity" and kind == "T":
                    mat = np.eye(S)
                    i += 1
                elif tok[i] == "uniform":
                    mat = np.full((S, width), 1.0 / width)
                    i += 1
                else:
                    mat = numbers(S * width).reshape(S, width)
                for a in a_ids:
                    arr[a] = mat
        else:  # R: a : s : s' : o  value   (the reward of the transition)
            f = fields_until_value(4)
            if len(f) != 4:
                raise ValueError("only the 'R: a : s : s' : o value' form is supported")
            a_ids, s_ids = sel(f[0], "a"), sel(f[1], "s")
            if f[2] != "*" or f[3] != "*":
                raise ValueError("R entries that depend on s' or o are not supported")
            v = numbers(1)[0]
            for a in a_ids:
                for s in s_ids:
                    R[a, s] = v

    model = PomdpModel(states, actions, observations, T, O, R, start,
                       float(header["discount"][0]), (header.get("values") or ["reward"])[0])
    model.check(atol=1e-6)
    return model


def to_string(model: PomdpModel, comments: Iterable[str] = ()) -> str:
    buf = io.StringIO()
    write_cassandra(model, buf, comments)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Alpha-vector policies (APPL / SARSOP .policy files, t13)
# --------------------------------------------------------------------------

def read_policy_xml(source: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an APPL ``.policy`` file into ``(Gamma, actions)``.

    ``Gamma[k]`` is the k-th alpha vector over the file's states and
    ``actions[k]`` its action index. Both the dense ``<Vector>`` and the
    ``<SparseVector><Entry>i v</Entry>...`` forms are read. ``obsValue`` is
    only used by factored (MOMDP) models and must be 0 here.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(source).getroot()
    block = root.find("AlphaVector")
    if block is None:
        raise ValueError(f"{source}: no <AlphaVector> element")
    length = int(block.get("vectorLength"))
    vectors, actions = [], []
    for el in block:
        if el.get("obsValue", "0") != "0":
            raise ValueError(f"{source}: obsValue != 0 (factored model) is not supported")
        v = np.zeros(length)
        if el.tag == "Vector":
            vals = np.array([float(x) for x in (el.text or "").split()])
            if vals.size != length:
                raise ValueError(f"{source}: vector of length {vals.size}, expected {length}")
            v[:] = vals
        elif el.tag == "SparseVector":
            for entry in el.findall("Entry"):
                i, val = entry.text.split()
                v[int(i)] = float(val)
        else:
            continue
        vectors.append(v)
        actions.append(int(el.get("action")))
    if not vectors:
        raise ValueError(f"{source}: no alpha vectors")
    declared = block.get("numVectors")
    if declared is not None and int(declared) != len(vectors):
        raise ValueError(f"{source}: numVectors={declared} but {len(vectors)} vectors were read")
    return np.vstack(vectors), np.asarray(actions, dtype=np.int64)


def write_policy_xml(gamma: np.ndarray, actions: Sequence[int], out: str | Path, model_name: str = "") -> None:
    """Write alpha vectors in APPL's ``.policy`` format (dense vectors)."""
    gamma = np.atleast_2d(np.asarray(gamma, dtype=float))
    lines = [
        '<?xml version="1.0" encoding="ISO-8859-1"?>',
        f'<Policy version="0.1" type="value" model="{model_name}">',
        f'<AlphaVector vectorLength="{gamma.shape[1]}" numObsValue="1" numVectors="{gamma.shape[0]}">',
    ]
    for v, a in zip(gamma, actions):
        lines.append(f'<Vector action="{int(a)}" obsValue="0">' + " ".join(repr(float(x)) for x in v) + " </Vector>")
    lines += ["</AlphaVector>", "</Policy>", ""]
    Path(out).write_text("\n".join(lines), encoding="ascii")


def qmdp_alpha_vectors(model: PomdpModel, tol: float = 1e-9, max_iter: int = 100_000) -> np.ndarray:
    """One alpha vector per action, ``Q_MDP(s, a)`` (Littman et al. 1995).

    The fully observable MDP on the file's T and R, solved by value iteration.
    A valid (lower-quality) alpha-vector policy: used to test the policy
    reader and AlphaPolicy without a solver, and as the QMDP baseline.
    """
    V = np.zeros(len(model.states))
    for _ in range(max_iter):
        Q = model.R + model.discount * (model.T @ V)        # (A, S)
        V_new = Q.max(axis=0)
        if np.max(np.abs(V_new - V)) < tol:
            return model.R + model.discount * (model.T @ V_new)
        V = V_new
    raise RuntimeError("value iteration did not converge")
