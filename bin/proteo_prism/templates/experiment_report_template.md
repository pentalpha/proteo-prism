# Experiment Report: `{{EXPERIMENT_NAME}}`

- **Experiment Type:** `{{EXPERIMENT_TYPE}}`
- **Started At:** `{{STARTED_AT}}` | **Finished At:** `{{FINISHED_AT}}` | **Total Runtime:** `{{TOTAL_RUNTIME}}`
- **PLM Encoder:** `{{PLM_MODEL}}`
- **GO Clustering Used:** `{{CLUSTERING_NAME}}` (Representative Selection: `{{REP_SELECTION_DESC}}`)
- **Protein Split Used:** `{{SPLIT_NAME}}` (Trained Splits: `{{ACTIVE_SPLITS_STR}}` of `{{N_SPLITS}}`)
- **Tasks Trained:** `{{TASKS_TRAINED_STR}}`
- **Minimum Positive Samples for Metric Evaluation:** `{{MIN_EVAL_POSITIVES}}`
- **Experiment Artifacts Directory:** `{{EXPERIMENT_REL_DIR}}`

---

## 1. Sample & Split Summary

| Subset | Proteins | Notes |
|---|---:|---|
| Eligible Split Universe | {{TOTAL_SPLIT_PROTEINS}} | Validated embeddings + chronological split |
| Training Pool (`N_SPLITS = {{N_SPLITS}}`) | {{TRAIN_PROTEINS}} | Homology-disjoint UniRef90 cross-validation splits (active: `{{ACTIVE_SPLITS_STR}}`) |
| Chronological Time-Split Test Set | {{TEST_PROTEINS}} | Prospective evaluation (`date_created >= {{TIME_CUTOFF}}`, all rows kept) |
| DeepLoc Listed Subset | {{DEEPLOC_TOTAL_PROTEINS}} | Train: {{DEEPLOC_TRAIN_PROTEINS}} / Test: {{DEEPLOC_TEST_PROTEINS}} (unlisted = `all-NaN`) |

---

## 2. Selected Representative Clusters & Task Configurations

{{TASK_CONFIG_TABLE}}

---

## 3. Main Validation Metrics — Leave-Out Out-of-Fold (OOF) Performance

> **Primary Validation Metric:** Out-of-Fold (OOF) metrics are computed on the stitched leave-out validation predictions across the trained splits (`{{ACTIVE_SPLITS_STR}}`), keeping 100% of validation rows (including `all-NaN` rows). Columns with fewer than `{{MIN_EVAL_POSITIVES}}` positive examples in the evaluated OOF slice are excluded strictly during metric calculation.

### 3.1 Stitched Out-of-Fold (OOF) Validation (`{{ACTIVE_SPLITS_STR}}`)

{{OOF_METRICS_TABLE}}

### 3.2 Per-Split Validation Summary (`{{N_ACTIVE_SPLITS}}` Trained Split Models per Cluster)

{{FOLD_SUMMARY_TABLE}}

---

## 4. Final Testing Metrics — Chronological Time-Split Test Set

> **Time-Split Test Evaluation (Separate from Validation):** Computed on the held-out chronological Test set (`{{TEST_PROTEINS}}` proteins, all rows kept) as the arithmetic mean of the `{{N_ACTIVE_SPLITS}}` trained split models per cluster (with GO hierarchy consistency post-processing for GO tasks).

{{TEST_METRICS_TABLE}}

---

## 5. Soft Labeling, RNS & GBDT Hyperparameters

{{HYPERPARAMETERS_SECTION}}

---

## 6. Generated Visual Diagnostics, Logs & Artifacts

- **Real-Time Experiment Log:** `{{EXPERIMENT_REL_DIR}}/training.log`
- **Per-Split Unbuffered GBDT Logs (`stdout` / `stderr`):** `{{EXPERIMENT_REL_DIR}}/runs/<cluster_id>/split_<k>/gbdt_stdout.log` & `gbdt_stderr.log`
- **Overall Progress JSON & Figure:** `{{EXPERIMENT_REL_DIR}}/overall_progress.json` & `{{EXPERIMENT_REL_DIR}}/figures/overall_progress.png`
- **Stats JSON:** `{{EXPERIMENT_REL_DIR}}/stats.json`
- **Representative Cluster Map:** `{{EXPERIMENT_REL_DIR}}/figures/significant_clusters_selection.png`
- **Validation vs. Time-Split Test Summary Plot:** `{{EXPERIMENT_REL_DIR}}/figures/phase1_metrics_summary.png`
- **Saved Per-Split & OOF/Ensemble Predictions:** `{{EXPERIMENT_REL_DIR}}/predictions/`
- **Saved GBDT Models:** `{{EXPERIMENT_REL_DIR}}/models/`
