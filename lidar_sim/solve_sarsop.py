"""Generate one maze's POMDP, solve it with SARSOP and keep the policy and its log (t12).

    python solve_sarsop.py --maze small/m5_a
    python solve_sarsop.py --maze small/m5_a --lam 200 --precision 0.01 --timeout 3600
    POMDPSOL=/path/to/pomdpsol python solve_sarsop.py --maze medium/m10_a --timeout 43200

Everything goes to ``<out>/<size>_<maze>_lam<λ>/`` (default ``results/sarsop``):

    model.pomdp, model.obs.json   the exported model (build_pomdp.export)
    policy.policy                 SARSOP's alpha vectors (read by AlphaPolicy, t13)
    pomdpsol.log                  SARSOP's own output
    trace.csv                     time, lower/upper bound, gap and size at every row SARSOP printed (t12.0)
    solve.json                    wall time, peak memory, final bounds and relative gap (t12.1)

The solver is APPL's ``pomdpsol`` (github.com/AdaCompNUS/sarsop). It is found
through ``--pomdpsol``, then the ``POMDPSOL`` environment variable, then PATH.
See docs/explanations/t12_sarsop.md for how to build it.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from build_pomdp import export
from runner import resolve_maze
from sim_config import DEFAULT_CONFIG_PATH, ConfigError, load_config

log = logging.getLogger("solve_sarsop")

_ROW = re.compile(r"^\s*([\d.]+)\s+(\d+)\s+(\d+)\s+(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s+([\d.eE+-]+)\s+(\d+)\s+(\d+)\s*$")
TRACE_FIELDS = ("time_s", "trials", "backups", "lower", "upper", "precision", "rel_gap", "alphas", "beliefs")


@dataclass
class SolveResult:
    maze: str
    lam: float
    gamma: float
    precision_target: float
    timeout_s: float
    wall_s: float
    peak_rss_mb: float | None
    returncode: int
    lower: float | None
    upper: float | None
    rel_gap: float | None
    target_reached: bool
    n_alphas: int | None
    states: int
    observations: int


def rel_gap(lower: float, upper: float) -> float:
    """(upper − lower) / |lower|: the gap as a fraction of the value (t12.0 asks for < 1%)."""
    return (upper - lower) / max(abs(lower), 1e-12)


def parse_trace(text: str) -> list[dict]:
    """The rows of SARSOP's progress table, in order (the final summary row repeats the last one)."""
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line)
        if not m:
            continue
        t, trials, backups, lb, ub, prec, alphas, beliefs = m.groups()
        lb, ub = float(lb), float(ub)
        row = {"time_s": float(t), "trials": int(trials), "backups": int(backups), "lower": lb, "upper": ub,
               "precision": float(prec), "rel_gap": rel_gap(lb, ub), "alphas": int(alphas), "beliefs": int(beliefs)}
        if rows and all(rows[-1][k] == row[k] for k in ("time_s", "trials", "backups", "lower", "upper")):
            rows[-1] = row
            continue
        rows.append(row)
    return rows


def _vm_hwm_kib(pid: int) -> int:
    """The process's peak resident memory so far, from /proc/<pid>/status (0 when unavailable)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def find_pomdpsol(explicit: str | None) -> str:
    for cand in (explicit, os.environ.get("POMDPSOL"), shutil.which("pomdpsol")):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise FileNotFoundError("pomdpsol not found: pass --pomdpsol, set POMDPSOL or put it on PATH "
                            "(build steps in docs/explanations/t12_sarsop.md)")


def run_dir_name(maze_name: str, lam: float) -> str:
    return f"{maze_name.replace('/', '_')}_lam{lam:g}"


def solve(cfg, maze, out_root: str | Path, pomdpsol: str, precision: float = 0.01,
          timeout_s: float = 3600, extra_args: Sequence[str] = ()) -> tuple[Path, SolveResult]:
    """Export, solve and record one maze. Returns the run folder and the summary."""
    run = Path(out_root) / run_dir_name(maze.name, cfg.pomdp.lam)
    run.mkdir(parents=True, exist_ok=True)
    exp, model_path, _ = export(cfg, maze, run / "model.pomdp")
    policy_path = run / "policy.policy"
    cmd = [pomdpsol, str(model_path), "--precision", repr(precision), "--timeout", repr(float(timeout_s)),
           "-o", str(policy_path), *extra_args]
    log.info("%s", " ".join(cmd))
    t0 = time.monotonic()
    with open(run / "pomdpsol.log", "w+") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        hwm_kib = 0
        while proc.poll() is None:
            hwm_kib = max(hwm_kib, _vm_hwm_kib(proc.pid))
            time.sleep(0.05)
        wall = time.monotonic() - t0
        logf.seek(0)
        text = logf.read()
    # ru_maxrss of a child started from Python also counts the Python pages it was forked with, so the
    # solver's own peak comes from /proc (Linux). Elsewhere it stays 0 and solve.json says null.
    peak_kib = hwm_kib or None
    trace = parse_trace(text)
    with open(run / "trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        w.writeheader()
        w.writerows(trace)
    last = trace[-1] if trace else None
    result = SolveResult(
        maze=maze.name, lam=cfg.pomdp.lam, gamma=cfg.pomdp.gamma, precision_target=precision,
        timeout_s=float(timeout_s), wall_s=round(wall, 3), peak_rss_mb=round(peak_kib / 1024, 1) if peak_kib else None,
        returncode=proc.returncode,
        lower=last["lower"] if last else None, upper=last["upper"] if last else None,
        rel_gap=last["rel_gap"] if last else None,
        target_reached="target precision reached" in text,
        n_alphas=last["alphas"] if last else None,
        states=len(exp.model.states), observations=len(exp.model.observations),
    )
    (run / "solve.json").write_text(json.dumps(asdict(result), indent=1))
    if proc.returncode != 0 or not policy_path.exists():
        raise RuntimeError(f"pomdpsol failed (exit {proc.returncode}); see {run / 'pomdpsol.log'}")
    return run, result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export one maze's POMDP and solve it with SARSOP (t12).")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--maze", help="override maze.name, e.g. small/m5_a")
    p.add_argument("--lam", type=float, help="override pomdp.lam")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--precision", type=float, default=0.01, help="SARSOP target gap, absolute (default 0.01)")
    p.add_argument("--timeout", type=float, default=3600, help="seconds (default 3600)")
    p.add_argument("--pomdpsol", help="path to the pomdpsol binary")
    p.add_argument("--out", default="results/sarsop")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    overrides = list(args.overrides)
    if args.maze:
        overrides.append(f"maze.name={args.maze}")
    if args.lam is not None:
        overrides.append(f"pomdp.lam={args.lam}")
    try:
        solver = find_pomdpsol(args.pomdpsol)
        cfg = load_config(args.config, overrides)
        maze = resolve_maze(cfg)
        run, r = solve(cfg, maze, args.out, solver, args.precision, args.timeout)
    except (ConfigError, KeyError, OSError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 2
    log.info("%s: bounds [%.4f, %.4f], gap %.3f%%, %.1f s, %s MB, %d alphas -> %s",
             r.maze, r.lower, r.upper, 100 * r.rel_gap, r.wall_s, r.peak_rss_mb, r.n_alphas, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
