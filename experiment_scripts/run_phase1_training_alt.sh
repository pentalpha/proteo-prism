#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

TEST_PERC="${1:-0.08}"
N_SPLITS="${2:-5}"
MIN_PROTEINS="${3:-40}"
MIN_CLUSTER_SIZE_1="50"
MAX_CLUSTER_SIZE_1="60"
MIN_CLUSTER_SIZE_2="80"
MAX_CLUSTER_SIZE_2="90"
MIN_CLUSTER_SIZE_3="120"
MAX_CLUSTER_SIZE_3="130"
REP_PERC="${6:-0.08}"
SPLITS_MODE="${7:-first_last}"
EXPERIMENT_TYPE="${8:-phase1_mf_bp_20_30_interpro_taxid}"
EXPORT_ONNX="${9:-0}"
read -r -a TASKS_ARR <<< "${TASKS:-MF BP}"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

EXTRA_ARGS=()
if [[ "${EXPORT_ONNX}" == "1" || "${EXPORT_ONNX,,}" == "true" ]]; then
    EXTRA_ARGS+=(--export-onnx)
fi

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc "${TEST_PERC}" \
    --n-splits "${N_SPLITS}" \
    --min-proteins "${MIN_PROTEINS}" \
    --min-cluster-size "${MIN_CLUSTER_SIZE_1}" \
    --max-cluster-size "${MAX_CLUSTER_SIZE_1}" \
    --tasks "${TASKS_ARR[@]}" \
    --rep-perc "${REP_PERC}" \
    --splits-mode "${SPLITS_MODE}" \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "${EXPERIMENT_TYPE}" \
    "${EXTRA_ARGS[@]}" \
    "${@:10}"

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc "${TEST_PERC}" \
    --n-splits "${N_SPLITS}" \
    --min-proteins "${MIN_PROTEINS}" \
    --min-cluster-size "${MIN_CLUSTER_SIZE_2}" \
    --max-cluster-size "${MAX_CLUSTER_SIZE_2}" \
    --tasks "${TASKS_ARR[@]}" \
    --rep-perc "${REP_PERC}" \
    --splits-mode "${SPLITS_MODE}" \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "${EXPERIMENT_TYPE}" \
    "${EXTRA_ARGS[@]}" \
    "${@:10}"

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc "${TEST_PERC}" \
    --n-splits "${N_SPLITS}" \
    --min-proteins "${MIN_PROTEINS}" \
    --min-cluster-size "${MIN_CLUSTER_SIZE_3}" \
    --max-cluster-size "${MAX_CLUSTER_SIZE_3}" \
    --tasks "${TASKS_ARR[@]}" \
    --rep-perc "${REP_PERC}" \
    --splits-mode "${SPLITS_MODE}" \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "${EXPERIMENT_TYPE}" \
    "${EXTRA_ARGS[@]}" \
    "${@:10}"
