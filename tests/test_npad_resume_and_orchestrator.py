"""Unit tests for Phase 1 split-level resume, concurrent disk aggregation, and NPAD Slurm orchestrator."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from npad_slurm_orchestrator import (
    OrchestratorConfig,
    TaskProgress,
    TaskSupervisorState,
    build_sbatch_command,
    evaluate_task_action,
    inspect_experiment_progress,
    make_slurm_job_name,
    parse_squeue_output,
    run_orchestrator_loop,
    select_excluded_nodes,
)
from proteo_prism.phase1_data import load_best_extra_features
from proteo_prism.progress_tracker import OverallProgressTracker
from train_phase1_classifiers import (
    _build_experiment_signature,
    collect_experiment_cluster_summaries,
    find_matching_incomplete_experiment,
    is_cluster_completed_on_disk,
    is_split_completed_on_disk,
    rebuild_incremental_val_metrics,
)


def _write_fake_split(
    exp_dir: Path,
    cluster_id: str,
    fold_k: int,
    fit_time_sec: float = 12.5,
    overall_score: float = 0.72,
    save_model: bool = True,
) -> None:
    split_dir = exp_dir / "runs" / cluster_id / f"split_{fold_k}"
    split_dir.mkdir(parents=True, exist_ok=True)
    np.save(split_dir / "val_pred.npy", np.zeros((4, 3), dtype=np.float32))
    np.save(split_dir / "test_pred.npy", np.zeros((4, 3), dtype=np.float32))
    (split_dir / "val_ids.json").write_text('["P1","P2","P3","P4"]', encoding="utf-8")
    (split_dir / "split_summary.json").write_text(
        json.dumps(
            {
                "fold": fold_k,
                "cluster_id": cluster_id,
                "fit_time_sec": fit_time_sec,
                "Overall Score": overall_score,
                "OWA Score": overall_score,
                "CWA Score": overall_score,
            }
        ),
        encoding="utf-8",
    )
    if save_model:
        m_dir = exp_dir / "models" / cluster_id
        m_dir.mkdir(parents=True, exist_ok=True)
        (m_dir / f"fold_{fold_k}.joblib").write_bytes(b"fake-model")


def _write_fake_cluster_completion(
    exp_dir: Path,
    base_ont: str,
    group_key: str,
    cluster_id: str,
    active_splits: list[int],
    overall_score: float = 0.75,
) -> None:
    for k in active_splits:
        _write_fake_split(exp_dir, cluster_id, k, overall_score=overall_score)
    preds_dir = exp_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    (preds_dir / f"{cluster_id}_val_preds.parquet").write_bytes(b"PAR1")
    (preds_dir / f"{cluster_id}_test_preds.parquet").write_bytes(b"PAR1")

    vm_dir = exp_dir / "validation_metrics"
    vm_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "group_key": group_key,
        "base_ontology": base_ont,
        "cluster_id": cluster_id,
        "completed_at": "2026-12-14T15:00:00",
        "config_used": {"base_ontology": base_ont, "cluster_id": cluster_id},
        "task_stats": {
            "base_ontology": base_ont,
            "cluster_id": cluster_id,
            "active_splits": active_splits,
            "oof_validation_combined": {"Overall Score": overall_score},
            "test_ensemble": {"Overall Score": overall_score},
            "cv_folds": [{"fold": k, "fit_time_sec": 12.5} for k in active_splits],
        },
        "incremental_val_entry": {
            "cluster_id": cluster_id,
            "folds": {f"split_{k}": {"Overall Score": overall_score} for k in active_splits},
            "oof_validation_main": {"Overall Score": overall_score},
        },
    }
    (vm_dir / f"{cluster_id}_cluster_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )


class TestNPADResumeAndOrchestrator(unittest.TestCase):
    def test_best_extra_features_recipe(self) -> None:
        ref = load_best_extra_features(PROJECT_ROOT / "data" / "refs" / "best_extra_features.json")
        self.assertEqual(ref["MF"], ["interpro", "taxid"])
        self.assertEqual(ref["BP"], ["interpro", "taxid"])
        self.assertEqual(ref["CC"], ["interpro", "taxid", "physic_core6_5bins"])
        self.assertEqual(ref["DEEPLOC"], [])

    def test_find_matching_incomplete_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ef = {
                "MF": ["interpro", "taxid"],
                "BP": ["interpro", "taxid"],
                "CC": ["interpro", "taxid", "physic_core6_5bins"],
                "DEEPLOC": [],
            }
            sig = _build_experiment_signature(
                plm_tag="esm2_150",
                plm_model="facebook/esm2_t30_150M_UR50D",
                test_perc=0.08,
                n_splits_param=5,
                active_splits=[0, 4],
                min_proteins=40,
                min_cluster_size=24,
                max_cluster_size=48,
                explicit_split_dir=None,
                explicit_clustering_dir=None,
                rep_perc=0.08,
                significant_k=None,
                min_eval_positives=5,
                nan_to_info_ratio=0.05,
                seed=1337,
                extra_by_task=ef,
            )

            # 1. Completed experiment (has stats.json) -> should be ignored
            done_dir = root / "2026-12-14_10-00-00_done"
            done_dir.mkdir()
            (done_dir / "experiment_config.json").write_text(
                json.dumps({"planned_tasks": ["MF", "BP", "CC", "DEEPLOC"], "signature": sig}),
                encoding="utf-8",
            )
            (done_dir / "stats.json").write_text("{}", encoding="utf-8")

            # 2. Incomplete experiment with different max_cluster_size -> ignored
            diff_sig = dict(sig)
            diff_sig["max_cluster_size"] = 30
            diff_dir = root / "2026-12-14_11-00-00_diff"
            diff_dir.mkdir()
            (diff_dir / "experiment_config.json").write_text(
                json.dumps({"planned_tasks": ["MF", "BP", "CC", "DEEPLOC"], "signature": diff_sig}),
                encoding="utf-8",
            )

            # 3. Matching incomplete experiment -> MUST be selected
            match_dir = root / "2026-12-14_12-00-00_match"
            match_dir.mkdir()
            (match_dir / "experiment_config.json").write_text(
                json.dumps({"planned_tasks": ["MF", "BP", "CC", "DEEPLOC"], "signature": sig}),
                encoding="utf-8",
            )

            found = find_matching_incomplete_experiment(root, sig, ["MF", "CC"])
            self.assertEqual(found, match_dir)

    def test_split_and_cluster_resume_and_concurrent_disk_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "2026-12-14_15-00-00_sim"
            active_splits = [0, 4]
            planned = {
                "MF": [{"cluster_id": "mf_c001", "group_key": "MF", "n_terms": 30}],
                "CC": [{"cluster_id": "cc_c001", "group_key": "CC", "n_terms": 25}],
            }

            # Worker MF completes split_0 only (simulating timeout mid-cluster)
            _write_fake_split(exp_dir, "mf_c001", 0, fit_time_sec=100.0, overall_score=0.71)
            # Worker CC completes both splits + cluster summary concurrently
            _write_fake_cluster_completion(exp_dir, "CC", "CC", "cc_c001", active_splits, overall_score=0.68)

            self.assertTrue(
                is_split_completed_on_disk(
                    exp_dir / "runs" / "mf_c001" / "split_0",
                    str(exp_dir / "models" / "mf_c001" / "fold_0.joblib"),
                    save_models=True,
                )
            )
            self.assertFalse(
                is_split_completed_on_disk(
                    exp_dir / "runs" / "mf_c001" / "split_4",
                    str(exp_dir / "models" / "mf_c001" / "fold_4.joblib"),
                    save_models=True,
                )
            )
            self.assertFalse(
                is_cluster_completed_on_disk(
                    "mf_c001", active_splits, exp_dir / "validation_metrics",
                    exp_dir / "predictions", exp_dir / "models", save_models=True,
                )
            )
            self.assertTrue(
                is_cluster_completed_on_disk(
                    "cc_c001", active_splits, exp_dir / "validation_metrics",
                    exp_dir / "predictions", exp_dir / "models", save_models=True,
                )
            )

            # Disk-backed tracker & incremental val metrics see BOTH MF (50%) and CC (100%)
            tracker = OverallProgressTracker(
                experiment_name=exp_dir.name,
                planned_tasks=planned,
                active_splits=active_splits,
                json_path=exp_dir / "overall_progress.json",
                plot_path=exp_dir / "figures" / "overall_progress.png",
            )
            snap = tracker.sync_from_disk(
                runs_dir=exp_dir / "runs",
                val_metrics_dir=exp_dir / "validation_metrics",
                planned_tasks=planned,
                current_task="MF",
            )
            self.assertEqual(snap["overall"]["n_models_done"], 3)
            self.assertEqual(snap["overall"]["n_models_planned"], 4)
            self.assertEqual(snap["tasks"]["CC"]["status"], "completed")
            self.assertEqual(snap["tasks"]["MF"]["status"], "in_progress")
            self.assertTrue((exp_dir / "figures" / "overall_progress.png").is_file())

            inc = rebuild_incremental_val_metrics(exp_dir, planned, active_splits)
            self.assertIn("MF", inc)
            self.assertIn("CC", inc)
            self.assertIn("split_0", inc["MF"]["folds"])

            tasks_stats, configs_used, missing = collect_experiment_cluster_summaries(
                exp_dir / "validation_metrics", planned, active_splits
            )
            self.assertEqual(list(tasks_stats.keys()), ["CC"])
            self.assertEqual(missing, {"MF": ["mf_c001"]})

            # Now MF completes split_4 + cluster summary
            _write_fake_cluster_completion(exp_dir, "MF", "MF", "mf_c001", active_splits, overall_score=0.74)
            tasks_stats2, configs_used2, missing2 = collect_experiment_cluster_summaries(
                exp_dir / "validation_metrics", planned, active_splits
            )
            self.assertEqual(missing2, {})
            self.assertEqual(list(tasks_stats2.keys()), ["MF", "CC"])
            self.assertEqual(list(configs_used2.keys()), ["MF", "CC"])

    def test_orchestrator_squeue_bad_nodes_and_retry_state_machine(self) -> None:
        squeue_txt = (
            "pprism_261214_1500_abcdef_MF | 12345 | R  | 01:23:45 | gpu02\n"
            "pprism_261214_1500_abcdef_BP | 12346 | PD | 0:00     | (Resources)\n"
        )
        parsed = parse_squeue_output(squeue_txt)
        self.assertEqual(parsed["pprism_261214_1500_abcdef_MF"]["state"], "R")
        self.assertEqual(parsed["pprism_261214_1500_abcdef_MF"]["reason_or_node"], "gpu02")
        self.assertEqual(parsed["pprism_261214_1500_abcdef_BP"]["state"], "PD")

        jname = make_slurm_job_name("2026-12-14_15-00-00_phase1_npad_24_48", "DEEPLOC")
        self.assertLessEqual(len(jname), 40)
        self.assertTrue(jname.endswith("_DEEPLOC"))

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp)
            (exp_dir / "bad_nodes.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"job_id": "101", "node": "gpu01"}),
                        json.dumps({"job_id": "102", "node": "gpu02"}),
                        json.dumps({"job_id": "103", "node": "gpu03"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Capped to 2 most recent bad nodes -> gpu03, gpu02
            excl = select_excluded_nodes(exp_dir, max_excluded_nodes=2)
            self.assertEqual(excl, ["gpu03", "gpu02"])

            cfg = OrchestratorConfig(
                fast_fail_threshold_sec=120,
                retry_cooldown_sec=120,
                max_cooldown_sec=600,
                max_fast_fails_per_task=3,
            )
            cmd = build_sbatch_command(exp_dir, "MF", jname, cfg, exclude_nodes=excl)
            self.assertIn("--exclude=gpu03,gpu02", cmd)
            self.assertIn("--partition=gpu-8-v100", cmd)

            # Fast failure (job 101 flagged in bad_nodes.jsonl) -> triggers cooldown
            st = TaskSupervisorState(
                task="MF",
                job_name=jname,
                last_job_id="101",
                last_submit_ts=1000.0,
                last_splits_done_at_submit=0,
            )
            prog = TaskProgress("MF", clusters_done=0, clusters_total=3, splits_done=0, splits_total=6)
            action, _ = evaluate_task_action(st, prog, None, {"101"}, now_ts=1015.0, cfg=cfg)
            self.assertEqual(action, "cooldown")
            self.assertEqual(st.fast_fail_streak, 1)
            self.assertAlmostEqual(st.next_eligible_submit_ts, 1135.0, places=1)

            # Still inside cooldown -> remains cooldown
            action2, _ = evaluate_task_action(st, prog, None, {"101"}, now_ts=1050.0, cfg=cfg)
            self.assertEqual(action2, "cooldown")

            # After cooldown expires -> ready to submit
            action3, _ = evaluate_task_action(st, prog, None, {"101"}, now_ts=1140.0, cfg=cfg)
            self.assertEqual(action3, "submit")

            # Simulate wall-clock timeout with progress (splits_done increased from 0 -> 2)
            st.last_job_id = "200"
            st.last_submit_ts = 1140.0
            st.last_splits_done_at_submit = 0
            st.next_eligible_submit_ts = 0.0
            st.normal_eligible_submit_ts = 0.0
            prog_after = TaskProgress("MF", clusters_done=1, clusters_total=3, splits_done=2, splits_total=6)
            action4, _ = evaluate_task_action(st, prog_after, None, {"101"}, now_ts=37140.0, cfg=cfg)
            self.assertEqual(action4, "submit")
            self.assertEqual(st.fast_fail_streak, 0)

    def test_orchestrator_busy_cluster_retry_throttling(self) -> None:
        cfg = OrchestratorConfig(
            fast_fail_threshold_sec=120,
            retry_cooldown_sec=120,
            max_cooldown_sec=600,
            busy_running_threshold=2,
            busy_retry_cooldown_sec=7200,
            max_fast_fails_per_task=3,
        )
        prog = TaskProgress("CC", clusters_done=0, clusters_total=3, splits_done=0, splits_total=6)
        st = TaskSupervisorState(
            task="CC",
            job_name="pprism_test_CC",
            last_job_id="501",
            last_submit_ts=10000.0,
            last_splits_done_at_submit=0,
            fast_fail_streak=2,  # Already near max_fast_fails_per_task=3
        )
        # When 2 tasks are already running, a bad-node fast-fail does NOT halt and uses 2h cooldown
        action, label = evaluate_task_action(
            st, prog, None, {"501"}, now_ts=10020.0, cfg=cfg, n_running_tasks=2
        )
        self.assertEqual(action, "cooldown")
        self.assertIn("2h00m", label)
        self.assertIsNone(st.halted_reason)
        self.assertAlmostEqual(st.next_eligible_submit_ts, 17220.0, places=1)

        # 30 minutes later, still 2 tasks running -> still throttled in cooldown
        action_still_busy, _ = evaluate_task_action(
            st, prog, None, {"501"}, now_ts=11820.0, cfg=cfg, n_running_tasks=2
        )
        self.assertEqual(action_still_busy, "cooldown")

        # If one running task finishes (n_running_tasks drops to 1) past normal cooldown -> wakes up immediately
        action_unbusy, _ = evaluate_task_action(
            st, prog, None, {"501"}, now_ts=11820.0, cfg=cfg, n_running_tasks=1
        )
        self.assertEqual(action_unbusy, "submit")

        # If 2 tasks stay running for the full 2h -> eligible again after 7200s
        action_after_2h, _ = evaluate_task_action(
            st, prog, None, {"501"}, now_ts=17225.0, cfg=cfg, n_running_tasks=2
        )
        self.assertEqual(action_after_2h, "submit")

    def test_orchestrator_dry_run_skips_completed_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "2026-12-14_15-00-00_dryrun"
            exp_dir.mkdir(parents=True)
            active_splits = [0, 4]
            exp_cfg = {
                "experiment_name": exp_dir.name,
                "planned_tasks": ["MF", "DEEPLOC"],
                "active_splits": active_splits,
                "planned_clusters_by_task": {
                    "MF": [{"cluster_id": "mf_c001", "group_key": "MF", "n_terms": 30}],
                    "DEEPLOC": [{"cluster_id": "deeploc_all", "group_key": "DEEPLOC", "n_terms": 10}],
                },
            }
            (exp_dir / "experiment_config.json").write_text(json.dumps(exp_cfg), encoding="utf-8")
            _write_fake_cluster_completion(exp_dir, "DEEPLOC", "DEEPLOC", "deeploc_all", active_splits)

            prog_map = inspect_experiment_progress(exp_dir, exp_cfg, save_models=True)
            self.assertTrue(prog_map["DEEPLOC"].is_complete)
            self.assertFalse(prog_map["MF"].is_complete)

            ok = run_orchestrator_loop(exp_dir, OrchestratorConfig(dry_run=True))
            self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()

