"""Write the Project B POMDP of one maze as a Cassandra .pomdp file (t10.1).

    python build_pomdp.py --maze small/m5_a --out results/pomdp/m5_a.pomdp
    python build_pomdp.py --maze small/m5_a --set pomdp.lam=200 --out m5_a_l200.pomdp

The model comes from the same config as runner.py (``motion``, ``sensing``,
``episode.step_cost``/``declare_cost``, ``maze.goal``) plus the ``pomdp``
section (λ, γ), so the file matches the simulator exactly. Next to the .pomdp
it writes ``<name>.obs.json``: the file's observation names and the sensing
code of each, which an alpha-vector policy needs to read GridEnv's
observations (t13). Then solve it with e.g.

    pomdpsol m5_a.pomdp --precision 0.01 --timeout 3600 -o m5_a.policy
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from pomdp_io import build_pomdp, write_cassandra
from runner import resolve_maze
from sim_config import DEFAULT_CONFIG_PATH, ConfigError, load_config

log = logging.getLogger("build_pomdp")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export one maze's POMDP in Cassandra's .pomdp format.")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                   help="YAML config, merged on top of configs/default.yaml (default: %(default)s)")
    p.add_argument("--maze", help="override maze.name, e.g. small/m5_a")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override any config value (repeatable), e.g. --set pomdp.lam=200")
    p.add_argument("--out", required=True, help="output .pomdp path")
    return p


def export(cfg, maze, out: str | Path):
    """Build and write the POMDP for ``maze``; returns (export, pomdp path, obs map path)."""
    exp = build_pomdp(
        maze.wall_map, maze.goal_cells,
        motion=cfg.to_motion_params(), sensing=cfg.to_sensing_params(),
        lam=cfg.pomdp.lam, gamma=cfg.pomdp.gamma,
        step_cost=cfg.episode.step_cost, declare_cost=cfg.episode.declare_cost,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = exp.model
    comments = [
        f"Project B POMDP (t10), maze {maze.name} ({maze.rows}x{maze.cols}), goal {sorted(maze.goal_cells)}",
        f"lambda={cfg.pomdp.lam} gamma={cfg.pomdp.gamma} step_cost={cfg.episode.step_cost} "
        f"declare_cost={cfg.episode.declare_cost}",
        f"motion p_steps={cfg.to_motion_params().p_steps} p_drift={cfg.motion.p_drift} "
        f"wall_mode={cfg.motion.wall_mode}; sensing R={cfg.sensing.R} p_miss={cfg.sensing.p_miss}",
        f"{len(m.states)} states (cells c<r>_<c>, init, term), {len(m.actions)} actions, "
        f"{len(m.observations)} observations (rays N,E,S,W; x = no wall seen; o_term)",
        f"config_hash={cfg.config_hash(maze.maze_hash)} (simulator part; lambda/gamma are above)",
    ]
    write_cassandra(m, out, comments)
    obs_path = out.with_suffix(".obs.json")
    obs_path.write_text(json.dumps({
        "maze": maze.name, "maze_hash": maze.maze_hash,
        "goal_cells": [list(g) for g in sorted(maze.goal_cells)],
        "lam": cfg.pomdp.lam, "gamma": cfg.pomdp.gamma,
        "states": m.states, "actions": m.actions,
        "observations": m.observations,
        "obs_codes": [int(c) for c in exp.obs_codes] + [None],
    }, indent=1))
    return exp, out, obs_path


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    overrides = list(args.overrides) + ([f"maze.name={args.maze}"] if args.maze else [])
    try:
        cfg = load_config(args.config, overrides)
        maze = resolve_maze(cfg)
        exp, out, obs = export(cfg, maze, args.out)
    except (ConfigError, KeyError, OSError, ValueError) as exc:
        log.error("%s", exc)
        return 2
    m = exp.model
    log.info("wrote %s: %d states, %d actions, %d observations (%d bytes); obs map %s",
             out, len(m.states), len(m.actions), len(m.observations), out.stat().st_size, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
