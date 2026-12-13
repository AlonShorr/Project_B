#!/usr/bin/env bash
# Reproduce one SARSOP solution from scratch (t12.2): export the POMDP, solve it, keep the policy and its log.
#
#   scripts/solve_sarsop.sh small/m5_a          # λ from configs/default.yaml (50)
#   scripts/solve_sarsop.sh small/m5_a 200      # another λ
#   POMDPSOL=~/sarsop/src/pomdpsol scripts/solve_sarsop.sh medium/m10_a 50 --timeout 43200
#
# Output: lidar_sim/results/sarsop/<size>_<maze>_lam<λ>/ (model, policy, log, trace.csv, solve.json).
# Building pomdpsol: docs/explanations/t12_sarsop.md.
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "usage: $0 <maze, e.g. small/m5_a> [lambda] [extra solve_sarsop.py options]" >&2
  exit 2
fi
maze="$1"; shift
lam_args=()
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then lam_args=(--lam "$1"); shift; fi
cd "$(dirname "$0")/../lidar_sim"
exec python solve_sarsop.py --maze "$maze" "${lam_args[@]}" "$@"
