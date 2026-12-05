# Experiment Report: `{{EXPERIMENT_NAME}}`

- **Experiment Type:** `{{EXPERIMENT_TYPE}}`
- **Started At:** `{{STARTED_AT}}` | **Finished At:** `{{FINISHED_AT}}` | **Total Runtime:** `{{TOTAL_RUNTIME}}`
- **PLM Encoder:** `{{PLM_MODEL}}`
- **GO Clustering Used:** `{{CLUSTERING_NAME}}`
- **Protein Split Used:** `{{SPLIT_NAME}}`
- **Minimum Positive Samples for Metric Evaluation:** `{{MIN_EVAL_POSITIVES}}`
- **Experiment Artifacts Directory:** `{{EXPERIMENT_REL_DIR}}`

---

## 1. Sample & Split Summary

| Subset | Proteins | Notes |
|---|---:|---|
| Eligible Split Universe | {{TOTAL_SPLIT_PROTEINS}} | Validated embeddings + chronological split |
| Training Pool (`N_SPLITS = {{N_SPLITS}}`) | {{TRAIN_PROTEINS}} | Homology-disjoint UniRef90 cross-validation splits |
| Chronological Test Set | {{TEST_PROTEINS}} | Prospective evaluation (`date_created >= {{TIME_CUTOFF}}`) |
| DeepLoc Annotated Subset | {{DEEPLOC_TOTAL_PROTEINS}} | Train: {{DEEPLOC_TRAIN_PROTEINS}} / Test: {{DEEPLOC_TEST_PROTEINS}} |

---

## 2. Selected Representative Clusters & Task Configurations

{{TASK_CONFIG_TABLE}}

---

## 3. Chronological Test Set Performance (5-Fold Ensemble Average)

> Predictions on the held-out chronological Test set are computed as the arithmetic mean of the 5 cross-validated Py-Boost GBDT models per task (with GO hierarchy consistency post-processing for MF, BP, and CC). Columns with fewer than `{{MIN_EVAL_POSITIVES}}` positive test examples are excluded strictly during metric calculation.

{{TEST_METRICS_TABLE}}

---

## 4. Leave-Out Cross-Validation Performance (Out-of-Fold)

### 4.1 Stitched Out-of-Fold (OOF) Evaluation Across All {{N_SPLITS}} Splits

{{OOF_METRICS_TABLE}}

### 4.2 Per-Fold Mean ± Std Across the {{N_SPLITS}} Models

{{FOLD_SUMMARY_TABLE}}

---

## 5. Soft Labeling, RNS & GBDT Hyperparameters

{{HYPERPARAMETERS_SECTION}}

---

## 6. Generated Visual Diagnostics & Artifacts

- **Stats JSON:** `{{EXPERIMENT_REL_DIR}}/stats.json`
- **Representative Cluster Map:** `{{EXPERIMENT_REL_DIR}}/figures/significant_clusters_selection.png`
- **Ensemble Performance Summary Plot:** `{{EXPERIMENT_REL_DIR}}/figures/phase1_metrics_summary.png`
- **Saved Predictions:** `{{EXPERIMENT_REL_DIR}}/predictions/`
- **Saved 5-Fold GBDT Ensembles:** `{{EXPERIMENT_REL_DIR}}/models/`

