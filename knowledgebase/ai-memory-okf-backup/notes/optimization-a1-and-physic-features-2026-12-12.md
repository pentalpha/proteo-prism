---
kind: note
abstract: Optimization A1 cluster-size speed/quality sweep (sweet-spot 24-48), IA x Freq performance scatter plots, and full-length Swiss-Prot physicochemical features (Core-6x5 and Core-8x4) integration.
entities:
- proteo-prism
- optimization-a1
- physic_features
- py-boost
tags:
- optimization-a1
- physic-features
- reporting
- 24-48
tier: semantic
type: Note
generated:
  by: process:ai-memory/3.7.4
  at: 2026-12-12T20:38:48Z
title: Optimization A1, Performance Maps & Physicochemical Features (2026-12-11 / 2026-12-12)
description: Optimization A1 cluster-size speed/quality sweep (sweet-spot 24-48), IA x Freq performance scatter plots, and full-length Swiss-Prot physicochemical features (Core-6x5 and Core-8x4) integration.
---
# Optimization A1, Performance Maps & Physicochemical Features (2026-12-11 / 2026-12-12)

## 1. Optimization A1: Cluster Size vs. Speed & Quality
- Implemented `bin/proteo_prism/speed_analysis.py`, `bin/proteo_prism/per_term_evaluation.py`, `bin/analyze_optimization_a1.py`, and `experiment_scripts/run_optimization_a1_report.sh`.
- Compared 7 cluster-size regimes with `interpro + taxid` (`10-20`, `20-30`, `24-48` with `MF+BP+CC`, `40-50`, `50-60`, `80-90`, `120-130`).
- **Per-term & debiased analysis** (`<exp_dir>/per_term_metrics.json`, strict `None` for OWA when `<5` positives or zero explicit negatives) proved:
  - The apparent `120-130` peak was sampling bias (`+24.4 pp` in MF CWA from a single median-IA cluster).
  - The `50-60` / `80-90` dip came from `best_trees = 1` early-stopping collapses on high-IA rare clusters (`mf_c21`, `mf_c14`, `bp_c53`).
  - **`24-48` (`MF+BP+CC`) is the practical sweet-spot**: #1 in debiased MF (`73.0%` CWA / `85.7%` Overall), stable BP (`60.9%` OOF / `57.4%` Test), strong CC (`71.5%` OOF / `60.8%` Test), zero collapses, and 209 total clusters (`MF+BP` 5-split projection ~64.0h).
- Report: `outputs/reports/optimization_a1_cluster_size_speed.md`.

## 2. IA x Freq Performance Scatter Plots
- Added `generate_performance_ia_freq_plots` in `bin/proteo_prism/reporting.py` and backfill script `bin/plot_experiment_performance_scatter.py` (`experiment_scripts/generate_perf_scatter_plots.sh`).
- Generates `figures/perf_ia_freq_oof.png` and `figures/perf_ia_freq_test.png` for every experiment: `RdBu` colormap (red=low, blue=high), colorbar scaled to observed `[min, max]`, 3 score columns (`OWA`, `CWA`, `Overall`), and an `All Tasks` bottom row.

## 3. Physicochemical Sequence Features (Full-Length Swiss-Prot)
- Implemented `bin/proteo_prism/physic_features.py` and `bin/build_physic_features.py` from `knowledgebase/bin/physic_features.py` using `uniprot_sprot.fasta.gz` (**574,627 proteins**, untruncated up to 35,213 aa).
- Quantile discretizers fit **only on training-split proteins** (`144,491` proteins, zero test leakage; bin edges saved to `data/pddb2/emb.physic_features_bins.json`).
- Output: `data/pddb2/emb.physic_features.parquet` (`6.14 MB`) with `physic_core6_5bins` (6 dims, `-2..+2`) and `physic_core8_4bins` (8 dims, quartiles).
- On the `156,976` sampled split proteins (`bin/analyze_physic_signatures.py`):
  - `physic_core6_5bins`: `11,796` unique signatures (median `6` proteins/sig, `82.0%` in groups `>=10`).
  - `physic_core8_4bins`: `19,849` unique signatures (median `3` proteins/sig, `70.0%` in groups `>=10`).
- Integrated into `bin/proteo_prism/prepared_datasets.py`; launched sequential `24-48` (`MF+BP+CC`) runs for `Core-6x5` and `Core-8x4` via `experiment_scripts/run_physic_experiments.sh` with stratified analysis in `bin/analyze_physic_features.py`.
