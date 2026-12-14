#!/usr/bin/env bash
# ==============================================================================
# Pipeline de Treinamento — Features Físico-Químicas (Core-6x5 e Core-8x4)
#
# Executa sequencialmente (MF + BP + CC, 8% test, 24-48 termos/cluster,
# rep_perc=8%, splits_mode=first_last):
#   1) Core-6 x 5 bins concatenado após interpro + taxid
#   2) Core-8 x 4 bins concatenado após interpro + taxid
# E gera o relatório comparativo estratificado por ontologia, IA e frequência.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PROJECT_DIR}/env/bin/python"
LOG_DIR="${PROJECT_DIR}/outputs/logs"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/physic_experiments_$(date +%Y-%m-%d_%H-%M-%S).log"

export HF_HOME="${PROJECT_DIR}/data/.hf_cache"
export PYTHONUNBUFFERED=1

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${RUN_LOG}"
}

# Ensure physicochemical parquet exists (skips automatically if already built)
"${PYTHON}" -u "${PROJECT_DIR}/bin/build_physic_features.py" 2>&1 | tee -a "${RUN_LOG}"

log "=== Experiment 1/2: 24-48 MF+BP+CC + Core-6 x 5 bins ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 24 \
    --max-cluster-size 48 \
    --tasks MF BP CC \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --extra-features interpro taxid physic_core6_5bins \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_cc_24_48_interpro_taxid_physic_core6_5bins" \
    2>&1 | tee -a "${RUN_LOG}"

log "Finished Core-6 x 5 bins! Generating preliminary comparison report ..."
"${PYTHON}" -u "${PROJECT_DIR}/bin/analyze_physic_features.py" 2>&1 | tee -a "${RUN_LOG}"

log "=== Experiment 2/2: 24-48 MF+BP+CC + Core-8 x 4 bins ==="
"${PYTHON}" -u "${PROJECT_DIR}/bin/train_phase1_classifiers.py" \
    --test-perc 0.08 \
    --n-splits 5 \
    --min-proteins 40 \
    --min-cluster-size 24 \
    --max-cluster-size 48 \
    --tasks MF BP CC \
    --rep-perc 0.08 \
    --splits-mode first_last \
    --extra-features interpro taxid physic_core8_4bins \
    --nan-to-info-ratio 0.05 \
    --plot-interval-sec 60 \
    --experiment-type "phase1_mf_bp_cc_24_48_interpro_taxid_physic_core8_4bins" \
    2>&1 | tee -a "${RUN_LOG}"

log "Finished Core-8 x 4 bins! Generating final comparison report ..."
"${PYTHON}" -u "${PROJECT_DIR}/bin/analyze_physic_features.py" 2>&1 | tee -a "${RUN_LOG}"

log "=== Both Physicochemical Feature Experiments Completed Successfully ==="

