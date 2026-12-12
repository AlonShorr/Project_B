"""Sweep the Project A thresholds and build its Pareto curve per maze (t8).

    python sweep_projecta.py --out results/t8                        # every maze of the three sizes
    python sweep_projecta.py --mazes small/m5_a small/m5_b --n-runs 200 --out results/t8_quick

The grid (ROADMAP_TECHNICAL.md §4, t8.0) is tau_declare x eps_col, plus
tau_loc and rho_amb one at a time around the Project A defaults: 28 configs.
Every (maze, config) pair writes one runner CSV (with its config sidecar)
under ``<out>/<size>_<maze>/``, and is skipped if that CSV already exists, so
an interrupted sweep resumes. ``--eps-col`` narrows the grid (the eps_col = 0
configs run every episode to the timeout, see docs/explanations/t8_projecta_pareto.md).
Then ``<out>/summary.csv`` gets one row per CSV under each maze's folder
(pareto.ParetoPoint) and, if matplotlib is installed, ``<out>/pareto.png``.
Every other setting comes from ``--config`` (default configs/default.yaml).
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path
from typing import Sequence

import pareto
from runner import resolve_maze, run_and_write
from sim_config import DEFAULT_CONFIG_PATH, load_config

log = logging.getLogger("sweep_projecta")

TAU_DECLARE = (0.8, 0.9, 0.95, 0.98, 0.99, 0.995)
EPS_COL = (0.0, 0.005, 0.02, 0.05)
EXTRA = (  # one knob at a time, the rest at the defaults
    {"tau_loc": 0.2}, {"tau_loc": 0.35},
    {"rho_amb": 0.3}, {"rho_amb": 0.7},
)
DEFAULT_MAZES = tuple(f"{size}/m{n}_{x}" for size, n in (("small", 5), ("medium", 10), ("large", 16)) for x in "abc")
PARAM_KEYS = tuple(f"projecta.{k}" for k in ("tau_declare", "eps_col", "tau_loc", "rho_amb", "tau_lost", "sep_min", "move_cost"))


def grid(eps_col: Sequence[float] = EPS_COL) -> list[dict[str, float]]:
    """The configs of the sweep, as projecta overrides (>= 20, t8.0)."""
    configs = [{"tau_declare": t, "eps_col": e} for t, e in itertools.product(TAU_DECLARE, eps_col)]
    configs += [dict(x) for x in EXTRA]
    return configs


def config_id(overrides: dict[str, float]) -> str:
    return "_".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sweep the Project A thresholds (t8).")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--mazes", nargs="+", default=list(DEFAULT_MAZES))
    p.add_argument("--n-runs", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eps-col", type=float, nargs="+", default=list(EPS_COL),
                   help="eps_col values of the grid (default: %(default)s)")
    p.add_argument("--summary-only", action="store_true",
                   help="run nothing: summarize the CSVs already under --out for --mazes")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("runner").setLevel(logging.WARNING)
    logging.getLogger("belief").setLevel(logging.ERROR)

    out = Path(args.out)
    points = []
    for maze_name in args.mazes:
        base = [*args.overrides, f"maze.name={maze_name}", "policy.name=projecta",
                f"run.n_runs={args.n_runs}", f"run.workers={args.workers}"]
        maze = resolve_maze(load_config(args.config, base))
        folder = out / maze_name.replace("/", "_")
        for ov in ([] if args.summary_only else grid(args.eps_col)):
            csv_path = folder / f"{config_id(ov)}.csv"
            if not csv_path.exists():
                cfg = load_config(args.config, base + [f"projecta.{k}={v}" for k, v in ov.items()]
                                  + [f"run.out={csv_path}"])
                run_and_write(cfg, maze=maze)
        # every CSV in the folder, so runs with different grids add up
        for csv_path in sorted(folder.glob("*.csv")):
            cid = csv_path.stem
            pt = pareto.summarize_csv(csv_path, PARAM_KEYS, label=cid)
            points.append(pt)
            log.info("%-14s %-32s fail %.4f [%.4f, %.4f]  T %.2f  (col %d, wrong %d, timeout %d)",
                     maze_name, cid, pt.fail, pt.fail_lo, pt.fail_hi, pt.T,
                     pt.n_collision, pt.n_wrong, pt.n_timeout)
    pareto.mark_frontier(points)
    summary = pareto.write_summary(points, out / "summary.csv")
    log.info("wrote %s (%d points)", summary, len(points))
    try:
        log.info("wrote %s", pareto.plot_pareto(points, out / "pareto.png", "Project A: mean T vs failure rate"))
    except ImportError:
        log.warning("matplotlib is not installed: no plot (summary.csv has every number)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
