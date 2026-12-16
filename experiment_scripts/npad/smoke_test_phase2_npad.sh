#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Proteo-PRISM — NPAD Phase 2 Quick Smoke Test
#
# Defaults to 2 optimization rounds (`N_ROUNDS=2`, `N_RANDOM_CONFIGS=2`,
# `significant_k=1` -> R1=1 cluster, R2=2 clusters with +1 nearest-R1 transfer)
# across `BP DEEPLOC` so all multi-round mechanics & trial table generation can
# be verified quickly on Slurm. Override `N_ROUNDS=3` to also test full 5-split
# training + raw test evaluation + ONNX export.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

N_ROUNDS="${N_ROUNDS:-2}" \
N_RANDOM_CONFIGS="${N_RANDOM_CONFIGS:-2}" \
PLANNED_TASKS="${PLANNED_TASKS:-BP DEEPLOC}" \
TIME_LIMIT="${TIME_LIMIT:-01:30:00}" \
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-25}" \
EXPERIMENT_TYPE="${EXPERIMENT_TYPE:-phase2_npad_smoke}" \
exec bash "${SCRIPT_DIR}/launch_phase2_npad.sh" --significant-k "${SIGNIFICANT_K:-1}" "$@"

