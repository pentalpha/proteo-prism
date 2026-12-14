#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Proteo-PRISM — NPAD Quick End-to-End Smoke Test (rep_perc=0.005 -> 1 cluster/ont)
#
# Validates login-node prep, `best_extra_features.json` (incl. CC physic_core6_5bins
# and DEEPLOC PLM-only), 4 parallel `gpu-8-v100` jobs, `nvidia-smi` pre-flight check,
# shared `<exp_dir>` aggregation, and `--finalize-only` in ~3-5 minutes.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TIME_LIMIT="${TIME_LIMIT:-01:00:00}" \
REP_PERC="${REP_PERC:-0.005}" \
SPLITS_MODE="${SPLITS_MODE:-first_last}" \
EXPERIMENT_TYPE="${EXPERIMENT_TYPE:-phase1_npad_smoke_24_48}" \
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-30}" \
exec bash "${SCRIPT_DIR}/launch_phase1_npad.sh" "$@"

