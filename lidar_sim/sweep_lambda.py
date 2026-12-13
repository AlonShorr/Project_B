"""Sweep λ for the SARSOP policy and put its Pareto curve next to Project A's (t14).

    python sweep_lambda.py --mazes small/m5_a small/m5_b small/m5_c --out results/t14
    python sweep_lambda.py --mazes small/m5_a --lams 5 50 500 --n-runs 200 --out results/t14_quick
    python sweep_lambda.py --mazes small/m5_a --summary-only --t8 results/t8/summary.csv --out results/t14

For every maze and every λ (default: 8 values log-spaced from 5 to 5000, plus 50):

1. solve the POMDP with SARSOP (solve_sarsop.solve), unless ``<out>/sarsop/<maze>_lam<λ>/solve.json``
   already exists, and
2. run the policy through the runner on the same seeds as t8, unless ``<out>/<maze>/lam<λ>.csv`` exists.

Then ``<out>/summary.csv`` has one pareto.ParetoPoint per (maze, λ), with the SARSOP bounds and the
λ-weighted score, and the lower convex hull of each maze (t14.2) is marked. With ``--t8`` the Project A
points of the same mazes are added to the plot ``<out>/pareto.png`` (t14.1). The policy that is optimal
for a given λ minimizes E[T] + λ·P(fail), so every λ-optimal policy lies on that hull; a failure rate
between two hull vertices is reached by picking one of the two policies at random at the start of each
episode (docs/explanations/t14_lambda_sweep.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import pareto
import solve_sarsop
from runner import resolve_maze, run_and_write
from sim_config import DEFAULT_CONFIG_PATH, load_config

log = logging.getLogger("sweep_lambda")

LAMS = (5, 13, 36, 50, 97, 260, 700, 1900, 5000)  # 5·10^(3k/7), rounded, k = 0..7, plus the default 50
DEFAULT_MAZES = ("small/m5_a", "small/m5_b", "small/m5_c")


def log_spaced(lo: float = 5, hi: float = 5000, n: int = 8) -> list[float]:
    """n values from lo to hi, evenly spaced in log (t14.0 asks for >= 8)."""
    return [float(x) for x in np.geomspace(lo, hi, n)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep λ for the SARSOP policy (t14).")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--mazes", nargs="+", default=list(DEFAULT_MAZES))
    p.add_argument("--lams", nargs="+", type=float, default=list(LAMS))
    p.add_argument("--n-runs", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--precision", type=float, default=0.01)
    p.add_argument("--timeout", type=float, default=900, help="SARSOP seconds per solve (default 900)")
    p.add_argument("--pomdpsol", help="path to the pomdpsol binary (else POMDPSOL or PATH)")
    p.add_argument("--summary-only", action="store_true", help="solve and run nothing: summarize what is under --out")
    p.add_argument("--t8", help="t8 summary.csv, to plot Project A's points on the same axes")
    p.add_argument("--out", required=True)
    return p


def _lam_of(stem: str) -> float:
    return float(stem.removeprefix("lam"))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("runner").setLevel(logging.WARNING)
    out = Path(args.out)
    solver = None if args.summary_only else solve_sarsop.find_pomdpsol(args.pomdpsol)
    points, extra = [], []
    for maze_name in args.mazes:
        folder = out / maze_name.replace("/", "_")
        for lam in ([] if args.summary_only else args.lams):
            base = [*args.overrides, f"maze.name={maze_name}", f"pomdp.lam={lam:g}"]
            cfg = load_config(args.config, base)
            maze = resolve_maze(cfg)
            run = out / "sarsop" / solve_sarsop.run_dir_name(maze_name, cfg.pomdp.lam)
            if not (run / "solve.json").exists():
                run, r = solve_sarsop.solve(cfg, maze, out / "sarsop", solver, args.precision, args.timeout)
                log.info("%s λ=%g: bounds [%.4f, %.4f], gap %.3f%%, %.1f s",
                         maze_name, lam, r.lower, r.upper, 100 * r.rel_gap, r.wall_s)
            csv_path = folder / f"lam{lam:g}.csv"
            if not csv_path.exists():
                run_cfg = load_config(args.config, base + [
                    "policy.name=alpha", f"run.n_runs={args.n_runs}", f"run.workers={args.workers}",
                    f"policy.params.alpha.pomdp_file={run / 'model.pomdp'}",
                    f"policy.params.alpha.policy_file={run / 'policy.policy'}",
                    f"run.out={csv_path}"])
                run_and_write(run_cfg, maze=maze)
        for csv_path in sorted(folder.glob("lam*.csv"), key=lambda p: _lam_of(p.stem)):
            lam = _lam_of(csv_path.stem)
            pt = pareto.summarize_csv(csv_path, label=f"sarsop_lam={lam:g}")
            pt.params = {"pomdp.lam": lam}
            sj = json.loads((out / "sarsop" / solve_sarsop.run_dir_name(maze_name, lam) / "solve.json").read_text())
            points.append(pt)
            extra.append({"lam": lam, "score": -(pt.T + lam * pt.fail), "lower": sj["lower"], "upper": sj["upper"],
                          "rel_gap": sj["rel_gap"], "solve_s": sj["wall_s"], "n_alphas": sj["n_alphas"]})
            log.info("%-12s λ=%-6g fail %.4f [%.4f, %.4f]  T %.2f  score %.3f  bounds [%.3f, %.3f]",
                     maze_name, lam, pt.fail, pt.fail_lo, pt.fail_hi, pt.T, extra[-1]["score"], sj["lower"], sj["upper"])
    if not points:
        log.error("no runs under %s", out)
        return 2
    pareto.mark_frontier(points)
    rows = [{**p.row(), **e} for p, e in zip(points, extra)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s (%d points)", out / "summary.csv", len(rows))
    try:
        plot_points = list(points)
        if args.t8:
            pa = [p for p in _read_points(args.t8) if p.maze in set(args.mazes)]
            plot_points += pa
        log.info("wrote %s", plot_compare(plot_points, out / "pareto.png"))
    except ImportError:
        log.warning("matplotlib is not installed: no plot (summary.csv has every number)")
    return 0


def _read_points(path: str | Path) -> list[pareto.ParetoPoint]:
    pts = []
    for r in pareto.read_csv(path):
        pts.append(pareto.ParetoPoint(
            label=r["label"], maze=r["maze"], n=int(r["n"]), fail=float(r["fail"]), fail_lo=float(r["fail_lo"]),
            fail_hi=float(r["fail_hi"]), T=float(r["T"]), T_lo=float(r["T_lo"]), T_hi=float(r["T_hi"]),
            n_collision=int(r["n_collision"]), n_wrong=int(r["n_wrong"]), n_timeout=int(r["n_timeout"]),
            T_success=float(r["T_success"]) if r.get("T_success") else None, params=json.loads(r["params"] or "{}")))
    return pts


def plot_compare(points: Sequence[pareto.ParetoPoint], out: str | Path, max_fail: float = 0.5) -> Path:
    """One panel per maze: SARSOP's λ points (with their hull) and Project A's t8 points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mazes = sorted({p.maze for p in points})
    fig, axes = plt.subplots(1, len(mazes), figsize=(4.4 * len(mazes), 3.8), squeeze=False)
    for ax, maze in zip(axes.flat, mazes):
        for kind, color, marker in (("sarsop", "C0", "o"), ("projecta", "C1", "s")):
            grp = [p for p in points if p.maze == maze and p.fail <= max_fail
                   and (p.label.startswith("sarsop")) == (kind == "sarsop")]
            if not grp:
                continue
            for p in grp:
                ax.errorbar(p.fail, p.T, xerr=[[p.fail - p.fail_lo], [p.fail_hi - p.fail]],
                            yerr=[[p.T - p.T_lo], [p.T_hi - p.T]], fmt=marker, ms=4, color=color,
                            ecolor="0.85", elinewidth=0.7, zorder=2)
            xy = [(p.fail, p.T) for p in grp]
            hull = sorted((p for p, h in zip(grp, pareto.lower_hull(xy)) if h), key=lambda p: p.fail)
            ax.plot([p.fail for p in hull], [p.T for p in hull], "-", color=color, lw=1,
                    label="SARSOP (λ sweep)" if kind == "sarsop" else "Project A (t8)")
        ax.set_title(maze, fontsize=9)
        ax.set_xlabel("failure rate")
        ax.set_ylabel("mean T")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    sys.exit(main())
