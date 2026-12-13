"""Pareto analysis of batch runs: failure rate against mean T, with confidence intervals (t8).

Each experiment is one runner CSV (one config on one maze). ``summarize_csv``
turns it into one point:

    fail      failure rate (collision + wrong declaration + timeout), 95% Wilson interval
    T         mean T over all episodes (the objective is E[T] + λ P(fail)), 95% bootstrap interval
    breakdown collision / wrong declaration / timeout counts, because they say which knob to turn

``non_dominated`` marks the points no other point beats on both axes, and
``lower_hull`` the vertices of the lower convex hull, the points a λ sweep can
reach (t14.2). ``plot_pareto`` draws one panel per maze (needs matplotlib).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

Z95 = 1.959963984540054


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (good near 0, unlike the normal one)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} must be in [0, n={n}]")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)       # exact ends (rounding leaves ~1e-19)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def bootstrap_mean_ci(x: Sequence[float], n_boot: int = 2000, level: float = 0.95,
                      seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean (seeded, so reruns give the same numbers)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("no samples")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


@dataclass
class ParetoPoint:
    label: str
    maze: str
    n: int
    fail: float
    fail_lo: float
    fail_hi: float
    T: float
    T_lo: float
    T_hi: float
    n_collision: int
    n_wrong: int
    n_timeout: int
    T_success: float | None
    params: dict = field(default_factory=dict)
    non_dominated: bool = False
    on_hull: bool = False

    def row(self) -> dict:
        d = asdict(self)
        d["params"] = json.dumps(self.params, sort_keys=True)
        return d


def summarize_rows(rows: Sequence[dict], label: str = "", params: dict | None = None,
                   n_boot: int = 2000) -> ParetoPoint:
    """One point from runner rows (dicts with at least ``T``, ``outcome`` and ``maze``)."""
    if not rows:
        raise ValueError("no rows")
    T = np.array([float(r["T"]) for r in rows])
    outcomes = [str(r["outcome"]) for r in rows]
    n = len(rows)
    n_col, n_wrong, n_to = (outcomes.count(o) for o in ("collision", "wrong_declaration", "timeout"))
    k = n_col + n_wrong + n_to
    lo, hi = wilson_interval(k, n)
    tlo, thi = bootstrap_mean_ci(T, n_boot=n_boot)
    succ = T[[o == "success" for o in outcomes]]
    mazes = {str(r.get("maze", "")) for r in rows}
    if len(mazes) != 1:
        raise ValueError(f"rows from several mazes: {sorted(mazes)}")
    return ParetoPoint(
        label=label, maze=mazes.pop(), n=n, fail=k / n, fail_lo=lo, fail_hi=hi,
        T=float(T.mean()), T_lo=tlo, T_hi=thi, n_collision=n_col, n_wrong=n_wrong, n_timeout=n_to,
        T_success=float(succ.mean()) if succ.size else None, params=dict(params or {}),
    )


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize_csv(path: str | Path, param_keys: Iterable[str] = (), label: str | None = None) -> ParetoPoint:
    """One point from a runner CSV; ``param_keys`` are columns (e.g. ``projecta.tau_declare``) to keep."""
    rows = read_csv(path)
    params = {k: _num(rows[0][k]) for k in param_keys if k in rows[0]}
    return summarize_rows(rows, label=label if label is not None else Path(path).stem, params=params)


def _num(v: str):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except (TypeError, ValueError):
        return v


def non_dominated(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Pareto mask for minimizing both coordinates (ties: identical points are all kept)."""
    pts = list(points)
    out = []
    for i, (f, t) in enumerate(pts):
        dominated = any(
            (f2 <= f and t2 <= t) and (f2 < f or t2 < t) for j, (f2, t2) in enumerate(pts) if j != i
        )
        out.append(not dominated)
    return out


def lower_hull(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Mask of the vertices of the lower-left convex hull of the Pareto set.

    These are the points that minimize T + λ fail for some λ >= 0 (t14.2):
    points between two vertices are reachable only by mixing two policies.
    """
    pts = list(points)
    nd = non_dominated(pts)
    idx = sorted((i for i in range(len(pts)) if nd[i]), key=lambda i: (pts[i][0], pts[i][1]))
    hull: list[int] = []
    for i in idx:
        while len(hull) >= 2:
            (x1, y1), (x2, y2), (x3, y3) = pts[hull[-2]], pts[hull[-1]], pts[i]
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:   # not a left turn: drop the middle
                hull.pop()
            else:
                break
        hull.append(i)
    mask = [False] * len(pts)
    for i in hull:
        mask[i] = True
    return mask


def mark_frontier(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Set ``non_dominated`` and ``on_hull`` within each maze."""
    for maze in {p.maze for p in points}:
        group = [p for p in points if p.maze == maze]
        xy = [(p.fail, p.T) for p in group]
        for p, nd, h in zip(group, non_dominated(xy), lower_hull(xy)):
            p.non_dominated, p.on_hull = nd, h
    return points


def write_summary(points: Sequence[ParetoPoint], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [p.row() for p in points]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def plot_pareto(points: Sequence[ParetoPoint], out: str | Path, title: str = "",
                max_fail: float | None = 0.5) -> Path:
    """One panel per maze: mean T (bootstrap CI) against failure rate (Wilson CI); frontier highlighted.

    Points failing more often than ``max_fail`` (the stuck eps_col=0 runs) would squash every other
    point into one corner, so they are left off and counted in the panel title. ``None`` keeps all.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mazes = sorted({p.maze for p in points})
    cols = min(3, len(mazes))
    rows = math.ceil(len(mazes) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)
    for ax, maze in zip(axes.flat, mazes):
        group = sorted((p for p in points if p.maze == maze), key=lambda p: p.fail)
        n_off = 0
        if max_fail is not None:
            n_off = sum(p.fail > max_fail for p in group)
            group = [p for p in group if p.fail <= max_fail]
        for p in group:
            ax.errorbar(p.fail, p.T, xerr=[[p.fail - p.fail_lo], [p.fail_hi - p.fail]],
                        yerr=[[p.T - p.T_lo], [p.T_hi - p.T]], fmt="o", ms=4,
                        color="C0" if p.non_dominated else "0.7", ecolor="0.8", elinewidth=0.8, zorder=2)
        front = [p for p in group if p.non_dominated]
        ax.plot([p.fail for p in front], [p.T for p in front], "-", color="C0", lw=1, zorder=1)
        ax.set_title(maze if not n_off else f"{maze} (+{n_off} off chart, fail > {max_fail:g})", fontsize=9)
        ax.set_xlabel("failure rate")
        ax.set_ylabel("mean T")
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(mazes):]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
