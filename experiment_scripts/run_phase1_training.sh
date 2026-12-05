#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"

CLUSTERING_DIR="${1:-${PROJECT_DIR}/outputs/go_clusterings/clustering-40-24-32}"
SPLIT_DIR="${2:-${PROJECT_DIR}/outputs/splits/protein_split-test_perc=0.10-splits=5-2026-12-03}"
SIGNIFICANT_K="${3:-1}"
MIN_EVAL_POSITIVES="${4:-5}"
EXPERIMENT_TYPE="${5:-phase1_central_clusters_24_32}"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"

"${PYTHON}" -u "${PROJECT_DIR}/bin/download_data.py" --with-embeddings
"${PYTHON}" -u "${PROJECT_DIR}/bin/select_significant_clusters.py" \
    --clustering-dir "${CLUSTERING_DIR}" \
    -k "${SIGNIFICANT_K}"
"${PYTHON}" -u "${PROJECT_DIR}/bin/prepare_training_datasets.py" \
    --clustering-dir "${CLUSTERING_DIR}" \
    --split-dir "${SPLIT_DIR}" \
    --significant-k "${SIGNIFICANT_K}"
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --clustering-dir "${CLUSTERING_DIR}" \
    --split-dir "${SPLIT_DIR}" \
    --significant-k "${SIGNIFICANT_K}" \
    --min-eval-positives "${MIN_EVAL_POSITIVES}" \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "${EXPERIMENT_TYPE}"
