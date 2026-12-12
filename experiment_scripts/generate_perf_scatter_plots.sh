#!/usr/bin/env bash
# ==============================================================================
# Gera Scatter Plots de Performance (IA x Freq) — OWA, CWA e Overall Score
# para todos os experimentos já concluídos em outputs/experiments/.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="/home/pita/fs/repos/doutorado/proteo-prism"
PYTHON_BIN="${PROJECT_DIR}/env/bin/python"

cd "${PROJECT_DIR}"

"${PYTHON_BIN}" "${PROJECT_DIR}/bin/plot_experiment_performance_scatter.py" "$@"

