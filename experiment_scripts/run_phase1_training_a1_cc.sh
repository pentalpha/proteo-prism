#!/usr/bin/env bash
# ==============================================================================
# Otimização A1 (MF + BP + CC): 24-48 e 20-50 termos por cluster
#
# Executa sequencialmente os experimentos com MF, BP e CC (rep_perc=8%,
# splits_mode=first_last, interpro+taxid) para as faixas:
#   1) 24 a 48 termos por cluster
#   2) 20 a 50 termos por cluster
# Atualizando o relatório consolidado da Otimização A1 ao final de cada um.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"
LOG_DIR="${PROJECT_DIR}/outputs/logs"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/a1_mf_bp_cc_24_48_and_20_50_$(date +%Y-%m-%d_%H-%M-%S).log"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${RUN_LOG}"
}

log "=== Starting A1 Experiment 1/2: 24-48 terms/cluster (MF + BP + CC) ==="

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 24 \
    --max-cluster-size 48 \
    --tasks MF BP CC \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_cc_24_48_interpro_taxid" \
    2>&1 | tee -a "${RUN_LOG}"

log "Finished 24-48 (MF+BP+CC)! Refreshing Optimization A1 report ..."
bash "${PROJECT_DIR}/experiment_scripts/run_optimization_a1_report.sh" 2>&1 | tee -a "${RUN_LOG}"

log "=== Starting A1 Experiment 2/2: 20-50 terms/cluster (MF + BP + CC) ==="

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 20 \
    --max-cluster-size 50 \
    --tasks MF BP CC \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_cc_20_50_interpro_taxid" \
    2>&1 | tee -a "${RUN_LOG}"

log "Finished 20-50 (MF+BP+CC)! Generating final Optimization A1 report ..."
bash "${PROJECT_DIR}/experiment_scripts/run_optimization_a1_report.sh" 2>&1 | tee -a "${RUN_LOG}"

log "=== Both MF+BP+CC Experiments (24-48 and 20-50) Completed Successfully ==="

