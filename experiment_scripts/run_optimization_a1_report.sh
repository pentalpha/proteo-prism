#!/usr/bin/env bash
# ==============================================================================
# Otimização A1: Comparação de Velocidade por Tamanho de Cluster e Projeções
#
# Descobre automaticamente os experimentos mais recentes da Otimização A1
# (20-30, 50-60, 80-90, 120-130 com MF+BP e interpro+taxid) — incluindo runs
# ainda em andamento — e gera o relatório Markdown, JSON e gráficos diagnósticos
# em outputs/reports/.
#
# Uso:
#   bash experiment_scripts/run_optimization_a1_report.sh
#   bash experiment_scripts/run_optimization_a1_report.sh --experiments <dir1> <dir2>
# ==============================================================================
set -euo pipefail

PROJECT_DIR="/home/pita/fs/repos/doutorado/proteo-prism"
PYTHON_BIN="${PROJECT_DIR}/env/bin/python"

cd "${PROJECT_DIR}"

"${PYTHON_BIN}" "${PROJECT_DIR}/bin/analyze_optimization_a1.py" "$@"

