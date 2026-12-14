---
kind: decision
tags:
- npad
- slurm
- phase1
- resume
- best_extra_features
tier: semantic
type: Decision
generated:
  by: process:ai-memory/3.7.4
  at: 2026-12-14T17:56:48Z
title: NPAD Slurm Parallel Phase 1 Training & Extra Features Architecture
---
# NPAD Slurm Parallel Phase 1 Training & Extra Features Architecture

## Core Architectural Decisions
- **Three-stage shared-workspace Slurm execution:** Login node runs `bin/train_phase1_classifiers.py --prepare-only --planned-tasks MF BP CC DEEPLOC` once (creating `<exp_dir>/experiment_config.json`, semi-ready Parquets, and `emb.physic_features.parquet`), `bin/npad_slurm_orchestrator.py` launches 4 concurrent single-ontology `gpu-8-v100` jobs (`experiment_scripts/npad/phase1_ontology_worker.slurm`) passing `--experiment-dir <exp_dir> --tasks <TASK> --skip-download`, and `--finalize-only` aggregates `stats.json`, figures, and the Markdown report once all planned tasks reach 100%.
- **Lock-free disk concurrency & split-level resume:** All atomic writes use host+PID+thread-unique temp files (`os.replace`); workers log to disjoint `training_<TASK>.log` files; each completed cluster writes `validation_metrics/<cluster_id>_cluster_summary.json`; `OverallProgressTracker.sync_from_disk` and `rebuild_incremental_val_metrics` reconstruct unified progress/metrics from disk so concurrent workers never overwrite each other and Slurm timeout resumptions skip completed clusters and splits (`[resume-skip]`).
- **NPAD `nvidia-smi` fast-fail resilience:** `phase1_ontology_worker.slurm` runs a pre-flight `timeout 20s nvidia-smi` + CuPy check; on failure it records the node in `<exp_dir>/bad_nodes.jsonl` and exits with code `42`. The orchestrator applies exponential cooldown (`120s`–`600s`), passes bounded `--exclude` (max 3 recent bad nodes), and re-queues fast-failing tasks independently without waiting for other ontologies to finish, while immediately re-queueing normal wall-clock timeouts.
- **Per-task extra features (`data/refs/best_extra_features.json`):** Complementary to `best_poolings.json`: `MF`/`BP` use `["interpro", "taxid"]`, `CC` uses `["interpro", "taxid", "physic_core6_5bins"]`, and `DEEPLOC` uses `[]` (PLM-only). Integrated across `phase1_data.py`, `train_phase1_classifiers.py`, `prepare_training_datasets.py`, `hf_pddb2.py`, `gpu_metamodel.py`, and `onnx_metamodel.py`.
- **NPAD scratch naming compatibility:** `prepared_datasets.py`, `hf_pddb2.py`, and `download_data.py` resolve both `<plm_tag>.<col>.parquet` and NPAD `release_2` `emb.<plm_tag>_<col>.parquet` naming conventions so scratch files can be symlinked into `data/pddb2/`.

## Key References
- Handoff & Phase B NPAD checklist: `knowledgebase/npad_slurm_adaptation.md`
- Unit tests: `tests/test_npad_resume_and_orchestrator.py`
- Related: [notes/optimization-a1-and-physic-features-2026-12-12.md](../notes/optimization-a1-and-physic-features-2026-12-12.md)
