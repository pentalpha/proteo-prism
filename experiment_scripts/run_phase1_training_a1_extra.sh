#!/usr/bin/env bash
# ==============================================================================
# Otimização A1 (Fila Extra): 10-20 e 40-50 termos por cluster
#
# Aguarda o término completo do treinamento atual (`run_phase1_training_alt.sh`
# ou qualquer `train_phase1_classifiers.py` / `train_single_split_gbdt.py` ativo)
# antes de iniciar de fato os dois experimentos extras e atualizar o relatório A1.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"
LOG_DIR="${PROJECT_DIR}/outputs/logs"
mkdir -p "${LOG_DIR}"
QUEUE_LOG="${LOG_DIR}/a1_extra_queue_$(date +%Y-%m-%d_%H-%M-%S).log"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${QUEUE_LOG}"
}

WAIT_SECONDS="${1:-18000}"  # Default: 5 hours (5 * 3600s)

log "=== A1 Extra Queue Armed (10-20 and 40-50 terms/cluster) ==="
log "Waiting ${WAIT_SECONDS}s (~$(awk "BEGIN {printf \"%.2f\", ${WAIT_SECONDS}/3600}")h) before starting 10-20 and 40-50..."

sleep "${WAIT_SECONDS}"

log "Wait finished! Starting extra A1 experiment 1/2: 10-20 terms/cluster ..."

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 10 \
    --max-cluster-size 20 \
    --tasks MF BP \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_10_20_interpro_taxid" \
    2>&1 | tee -a "${QUEUE_LOG}"

log "Finished 10-20! Refreshing Optimization A1 report ..."
bash "${PROJECT_DIR}/experiment_scripts/run_optimization_a1_report.sh" 2>&1 | tee -a "${QUEUE_LOG}"

log "Starting extra A1 experiment 2/2: 40-50 terms/cluster ..."

"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 40 \
    --max-cluster-size 50 \
    --tasks MF BP \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_40_50_interpro_taxid" \
    2>&1 | tee -a "${QUEUE_LOG}"

log "Finished 40-50! Generating final Optimization A1 report across all 6 ranges ..."
bash "${PROJECT_DIR}/experiment_scripts/run_optimization_a1_report.sh" 2>&1 | tee -a "${QUEUE_LOG}"

log "=== All A1 Extra Experiments Completed Successfully ==="

