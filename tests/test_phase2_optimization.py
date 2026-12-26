"""Unit tests for Phase 2 multi-round optimization, range refinement, nearest-rep transfer, trial table, and resume."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from npad_slurm_orchestrator import inspect_experiment_progress
from proteo_prism.optimization_utils import evaluate_predictions_filtered
from proteo_prism.phase2_optimization import (
    atomic_write_json,
    build_phase2_tracker_plan,
    compute_round_cluster_selections,
    ensure_round1_task_plan,
    ensure_round2_task_plan,
    ensure_round3_task_plan,
    estimate_cluster_valid_proteins_by_split,
    rebuild_optimization_trials_tables,
)
from proteo_prism.progress_tracker import (
    OverallProgressTracker,
    compute_model_duration_weight,
)
from proteo_prism.sample_metaparameters import (
    base_hyperparameter_space,
    compute_high_performance_space,
    config_dedup_key,
    extract_gbdt_and_soft_cfg,
    sample_hyperparameter_configs,
)
from train_phase1_classifiers import find_matching_incomplete_experiment
from train_phase2_classifiers import (
    build_phase2_experiment_signature,
    find_matching_incomplete_phase2_experiment,
)


def _synthetic_clusters_json() -> dict:
    # 5 synthetic BP clusters spread along freq_mean x ia_mean
    clusters = [
        {
            "cluster_id": f"bp_c00{i}",
            "n_terms": 25 + i,
            "n_proteins": 3000 + i * 500,
            "ia_min": 0.5 + i * 0.5,
            "ia_mean": 1.0 + i * 0.8,
            "ia_max": 1.5 + i * 0.8,
            "freq_min": 50,
            "freq_mean": 80.0 * (1.8 ** i),
            "freq_max": 400,
            "all_nan_y_with_cond_pct": {f"split_{k}": 60.0 for k in range(5)},
            "terms": [f"GO:{1000000 + i * 100 + t}" for t in range(25 + i)],
        }
        for i in range(5)
    ]
    return {"ontologies": {"bp": {"clusters": clusters}}}


def _synthetic_feat_manifest() -> dict:
    return {
        "n_splits": 5,
        "total_valid_proteins": 10000,
        "train_rows": 9000,
        "test_rows": 1000,
        "deeploc_train_rows": 2500,
        "deeploc_test_rows": 300,
        "folds": {
            f"fold_{k}": {
                "train_rows": 7200,
                "val_rows": 1800,
                "deeploc_train_rows": 2000,
                "deeploc_val_rows": 500,
            }
            for k in range(5)
        },
    }


class TestPhase2Optimization(unittest.TestCase):
    def test_hyperparameter_sampling_and_round2_range_expansion(self) -> None:
        cfgs = sample_hyperparameter_configs(10, seed=42, is_deeploc=False)
        self.assertEqual(len(cfgs), 10)
        for c in cfgs:
            self.assertIn("lr", c)
            self.assertAlmostEqual(c["lr"], c["lr_base"] * (10.0 ** (-c["lr_exponent"])), places=6)
            # Floats rounded to <= 3 decimals
            self.assertEqual(c["colsample"], round(c["colsample"], 3))
            self.assertIn(c["max_bin"], base_hyperparameter_space["ranges"]["max_bin"])

        gbdt_go, soft_go = extract_gbdt_and_soft_cfg(
            cfgs[0], {"Random Falses Min Perc": 0.19, "Random False Val": 0.23}, is_deeploc=False
        )
        self.assertIn("lr", gbdt_go)
        self.assertNotIn("Random Falses Min Perc", gbdt_go)
        assert soft_go is not None
        self.assertEqual(soft_go["Random Falses Min Perc"], cfgs[0]["Random Falses Min Perc"])

        _, soft_dl = extract_gbdt_and_soft_cfg(cfgs[0], {"Random Falses Min Perc": 0.19}, is_deeploc=True)
        self.assertIsNone(soft_dl)

        # Top 20% of 10 configs = top 2 configs
        c_top1 = {
            **cfgs[0],
            "max_depth": 6,
            "colsample": 0.200,
            "gd_steps": 2,
            "lambda_l2": 24,
        }
        c_top2 = {
            **cfgs[1],
            "max_depth": 8,
            "colsample": 0.400,
            "gd_steps": 2,
            "lambda_l2": 48,
        }
        scored = [(c_top1, 0.85), (c_top2, 0.82)] + [(cfgs[i], 0.50 + 0.01 * i) for i in range(2, 10)]
        refined, diag = compute_high_performance_space(scored, top_fraction=0.20, expand_fraction=0.10)
        self.assertEqual(diag["n_top_selected"], 2)
        # int: min=6, max=8, dist=2 -> [round(6 - 0.2)=6, round(8 + 0.2)=8]
        self.assertEqual(refined["ranges"]["max_depth"], [6, 8])
        # float: min=0.2, max=0.4, dist=0.2 -> [0.18, 0.42]
        self.assertEqual(refined["ranges"]["colsample"], [0.18, 0.42])
        # discrete_choice: NO +/-10% expansion -> only choices in [24, 48] and [2, 2]
        self.assertEqual(refined["ranges"]["gd_steps"], [2])
        self.assertEqual(refined["ranges"]["lambda_l2"], [24, 48])

    def test_duration_weight_and_raw_test_evaluation(self) -> None:
        # Formula: n_valid_proteins * (n_categories * 0.2)
        w = compute_model_duration_weight(n_valid_proteins=40000, n_categories=30)
        self.assertAlmostEqual(w, 40000.0 * (30.0 * 0.2), places=3)

        # Verify normalize_go=False keeps raw predictions without GO parent propagation
        rng = np.random.default_rng(7)
        y_pred = rng.uniform(0.0, 1.0, size=(40, 2)).astype(np.float32)
        y_cwa = (rng.uniform(0.0, 1.0, size=(40, 2)) > 0.7).astype(np.float32)
        y_owa = y_cwa.copy()
        weights = np.array([1.0, 2.0], dtype=np.float64)
        res_raw = evaluate_predictions_filtered(
            y_pred=y_pred,
            labels=["GO:0000001", "GO:0000002"],
            y_eval_cafa=y_cwa,
            y_eval_owa=y_owa,
            weights=weights,
            is_deeploc=False,
            min_positives=1,
            normalize_go=False,
        )
        self.assertIsNotNone(res_raw["Overall Score"])

    def test_three_round_plans_nearest_transfers_and_trial_table(self) -> None:
        clusters_json = _synthetic_clusters_json()
        feat_manifest = _synthetic_feat_manifest()
        valid_info = estimate_cluster_valid_proteins_by_split(clusters_json, feat_manifest)

        # significant_k=1 -> R1 selects 1 central cluster, R2 selects 2 clusters, R3 selects all 5
        sels = compute_round_cluster_selections(
            clusters_json=clusters_json,
            planned_tasks=["BP", "DEEPLOC"],
            significant_k=1,
        )
        self.assertEqual(len(sels["BP"]["round1_cluster_ids"]), 1)
        self.assertEqual(len(sels["BP"]["round2_cluster_ids"]), 2)
        self.assertEqual(len(sels["BP"]["round3_cluster_ids"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "2026-12-15_12-00-00_phase2_test"
            exp_dir.mkdir(parents=True)

            tracker_plan = build_phase2_tracker_plan(
                planned_tasks=["BP", "DEEPLOC"],
                selections_by_task=sels,
                cluster_valid_info=valid_info,
                n_rounds=3,
                n_random_configs=4,
                opt_active_splits=[0, 4],
                full_active_splits=[0, 1, 2, 3, 4],
                go_targets_base=exp_dir / "targets_go",
                dl_targets_dir=exp_dir / "targets_dl",
            )

            # Round 1 plan for BP & DEEPLOC share the exact same sampled configs `r1_cfg_000..003`
            r1_bp = ensure_round1_task_plan(
                exp_dir=exp_dir,
                task_upper="BP",
                selection_info=sels["BP"],
                n_random_configs=4,
                opt_active_splits=[0, 4],
                seed=1337,
            )
            r1_dl = ensure_round1_task_plan(
                exp_dir=exp_dir,
                task_upper="DEEPLOC",
                selection_info=sels["DEEPLOC"],
                n_random_configs=4,
                opt_active_splits=[0, 4],
                seed=1337,
            )
            self.assertEqual(len(r1_bp["trials"]), 4)
            self.assertEqual(r1_bp["sampled_configs"], r1_dl["sampled_configs"])

            # Simulate completing all 4 Round 1 BP trials (make trial index 2 the best: 0.81)
            scores_r1 = [0.61, 0.65, 0.81, 0.59]
            for tr, sc in zip(r1_bp["trials"], scores_r1):
                summary_p = exp_dir / tr["summary_rel_path"]
                atomic_write_json(
                    summary_p,
                    {
                        **tr,
                        "n_terms": 27,
                        "cluster_metadata": {"ia_mean": 2.6, "freq_mean": 259.2},
                        "oof_validation": {"Overall Score": sc, "OWA Score": sc, "CWA Score": sc, "n_evaluated_columns": 27},
                        "cv_folds": [
                            {"fold": 0, "n_valid_non_nan_train": 2880, "n_valid_non_nan_val": 720, "fit_time_sec": 10.0, "best_trees": 1200},
                            {"fold": 4, "n_valid_non_nan_train": 2880, "n_valid_non_nan_val": 720, "fit_time_sec": 11.0, "best_trees": 1300},
                        ],
                    },
                )

            # Build Round 2 plan for BP (n_random_configs // 2 = 2 refined configs per cluster)
            r2_bp = ensure_round2_task_plan(
                exp_dir=exp_dir,
                task_upper="BP",
                selection_info=sels["BP"],
                r1_plan=r1_bp,
                n_random_configs=4,
                opt_active_splits=[0, 4],
                seed=1337,
            )
            r1_cid = sels["BP"]["round1_cluster_ids"][0]
            for cid in sels["BP"]["round2_cluster_ids"]:
                c_trials = [t for t in r2_bp["trials"] if t["cluster_id"] == cid]
                if cid == r1_cid:
                    # Kept as representative -> NO duplicate transfer config (exact 2 trials)
                    self.assertEqual(len(c_trials), 2)
                    self.assertTrue(all(t["config_source"] == "round2_refined_random" for t in c_trials))
                else:
                    # New representative in Round 2 -> receives +1 nearest-R1 transfer (3 trials!)
                    self.assertEqual(len(c_trials), 3)
                    xfer = [t for t in c_trials if t["config_source"] == "round1_nearest_transfer"]
                    self.assertEqual(len(xfer), 1)
                    self.assertEqual(xfer[0]["source_cluster_id"], r1_cid)
                    self.assertEqual(
                        config_dedup_key(xfer[0]["sampled_config"]),
                        config_dedup_key(r1_bp["trials"][2]["sampled_config"]),
                    )

            # Verify upfront tracker plan matches exact trial count!
            planned_r12_bp = [it for it in tracker_plan["BP"] if it["round"] in (1, 2)]
            self.assertEqual(len(planned_r12_bp), len(r1_bp["trials"]) + len(r2_bp["trials"]))

            # Simulate completing Round 2 BP trials (give 0.84 to one R2 trial)
            for idx, tr in enumerate(r2_bp["trials"]):
                sc = 0.84 if idx == 0 else 0.72
                atomic_write_json(
                    exp_dir / tr["summary_rel_path"],
                    {
                        **tr,
                        "n_terms": 26,
                        "cluster_metadata": {"ia_mean": 1.8, "freq_mean": 144.0},
                        "oof_validation": {"Overall Score": sc, "OWA Score": sc, "CWA Score": sc, "n_evaluated_columns": 26},
                        "cv_folds": [
                            {"fold": 0, "n_valid_non_nan_train": 2880, "n_valid_non_nan_val": 720, "fit_time_sec": 9.5, "best_trees": 1100},
                            {"fold": 4, "n_valid_non_nan_train": 2880, "n_valid_non_nan_val": 720, "fit_time_sec": 10.5, "best_trees": 1150},
                        ],
                    },
                )

            # Build Round 3 plan across ALL 5 BP clusters
            r3_bp = ensure_round3_task_plan(
                exp_dir=exp_dir,
                task_upper="BP",
                selection_info=sels["BP"],
                r1_plan=r1_bp,
                r2_plan=r2_bp,
                full_active_splits=[0, 1, 2, 3, 4],
            )
            self.assertEqual(len(r3_bp["assignments"]), 5)
            opt_cids = set(sels["BP"]["round1_cluster_ids"]) | set(sels["BP"]["round2_cluster_ids"])
            for assign in r3_bp["assignments"]:
                cid = assign["cluster_id"]
                if cid in opt_cids:
                    self.assertTrue(assign["config_source"].startswith("best_own_round"))
                    self.assertEqual(assign["source_cluster_id"], cid)
                else:
                    self.assertTrue(assign["config_source"].startswith("nearest_round2_rep_transfer"))
                    self.assertIn(assign["source_cluster_id"], sels["BP"]["round2_cluster_ids"])

            # Rebuild trial table and verify mandatory columns from project_guidelines.md (line 270)
            tsv_p, csv_p, pq_p, n_rows = rebuild_optimization_trials_tables(exp_dir, ["BP", "DEEPLOC"])
            self.assertEqual(n_rows, len(r1_bp["trials"]) + len(r2_bp["trials"]))
            self.assertTrue(tsv_p.is_file() and csv_p.is_file() and pq_p.is_file())
            df = pl.read_parquet(pq_p)
            for col in (
                "task",
                "param_combination",
                "cluster_id",
                "ia_mean",
                "n_terms",
                "mean_valid_proteins_per_split",
                "total_valid_proteins_all_splits",
                "val_oof_overall_score",
            ):
                self.assertIn(col, df.columns)
            self.assertEqual(df["total_valid_proteins_all_splits"][0], 5760)
            self.assertEqual(df["mean_valid_proteins_per_split"][0], 2880.0)

            # Verify orchestrator progress inspection & OverallProgressTracker sync on Phase 2 layout
            exp_cfg = {
                "phase": 2,
                "experiment_name": exp_dir.name,
                "planned_tasks": ["BP"],
                "active_splits": [0, 1, 2, 3, 4],
                "planned_clusters_by_task": {"BP": tracker_plan["BP"]},
            }
            prog = inspect_experiment_progress(exp_dir, exp_cfg, save_models=True)
            self.assertEqual(prog["BP"].clusters_done, len(planned_r12_bp))
            self.assertEqual(prog["BP"].clusters_total, len(tracker_plan["BP"]))
            self.assertEqual(prog["BP"].splits_done, len(planned_r12_bp) * 2)

            tracker = OverallProgressTracker(
                experiment_name=exp_dir.name,
                planned_tasks={"BP": tracker_plan["BP"]},
                active_splits=[0, 1, 2, 3, 4],
                json_path=exp_dir / "overall_progress.json",
                plot_path=exp_dir / "figures" / "overall_progress.png",
            )
            # Create one split_summary.json in Round 3 to verify split-level progress tracking
            r3_first = [it for it in tracker_plan["BP"] if it["round"] == 3][0]
            r3_sp0 = exp_dir / "runs" / r3_first["runs_rel_dir"] / "split_0" / "split_summary.json"
            atomic_write_json(r3_sp0, {"fold": 0, "fit_time_sec": 15.0})
            snap = tracker.sync_from_disk(
                runs_dir=exp_dir / "runs",
                val_metrics_dir=exp_dir / "validation_metrics",
                planned_tasks={"BP": tracker_plan["BP"]},
                current_task="BP",
                active_training_tasks={"BP"},
            )
            self.assertGreater(snap["overall"]["duration_weight_planned"], 100000.0)
            self.assertEqual(snap["overall"]["n_models_done"], 1)
            self.assertTrue(snap["tasks"]["BP"]["is_actively_training"])
            self.assertIsNotNone(snap["tasks"]["BP"]["eta_remaining_sec"])
            self.assertNotEqual(snap["tasks"]["BP"]["eta_remaining_human"], "unknown")

            # When a task is NOT actively training, its ETA must be reported as `unknown`
            snap_idle = tracker.sync_from_disk(
                runs_dir=exp_dir / "runs",
                val_metrics_dir=exp_dir / "validation_metrics",
                planned_tasks={"BP": tracker_plan["BP"]},
                current_task=None,
                active_training_tasks=set(),
                save_after=False,
            )
            self.assertFalse(snap_idle["tasks"]["BP"]["is_actively_training"])
            self.assertIsNone(snap_idle["tasks"]["BP"]["eta_remaining_sec"])
            self.assertEqual(snap_idle["tasks"]["BP"]["eta_remaining_human"], "unknown")
            self.assertEqual(snap_idle["overall"]["eta_remaining_human"], "unknown")
            # Per-round progress breakdown (R1, R2, R3) is tracked per task
            bp_rounds = snap["tasks"]["BP"]["rounds"]
            self.assertEqual(set(bp_rounds.keys()), {"1", "2", "3"})
            self.assertEqual(bp_rounds["1"]["n_items_completed"], len(r1_bp["trials"]))
            self.assertEqual(bp_rounds["2"]["n_items_completed"], len(r2_bp["trials"]))
            self.assertEqual(bp_rounds["3"]["n_models_done"], 1)
            # OverallProgressTracker.save() auto-updates all four progress/quality figures together
            self.assertTrue((exp_dir / "figures" / "overall_progress.png").is_file())
            self.assertTrue((exp_dir / "figures" / "phase2_optimization_progression.png").is_file())
            self.assertTrue((exp_dir / "figures" / "final_qualities.png").is_file())
            self.assertTrue((exp_dir / "figures" / "phase2_hyperparameter_spaces.png").is_file())

            # Also verify stacked A3 + final_qualities.png when Round 3 clusters complete across tiers
            for r3_item, ov_sc in zip(
                [it for it in tracker_plan["BP"] if it["round"] == 3][:2],
                (0.64, 0.83),
            ):
                cid_r3 = r3_item["cluster_id"]
                atomic_write_json(
                    exp_dir / "validation_metrics" / f"{cid_r3}_cluster_summary.json",
                    {
                        "cluster_id": cid_r3,
                        "completed_at": "2026-12-20T12:00:00",
                        "task_stats": {
                            "n_targets": 26,
                            "active_splits": [0, 1, 2, 3, 4],
                            "cluster_metadata": {"ia_mean": 2.1, "freq_mean": 180.0},
                            "validation_oof": {"Overall Score": ov_sc, "CWA Score": ov_sc - 0.05, "OWA Score": ov_sc + 0.05},
                            "test_ensemble": {"Overall Score": ov_sc, "CWA Score": ov_sc - 0.04, "OWA Score": ov_sc + 0.04},
                        },
                    },
                )
            tracker.sync_from_disk(
                runs_dir=exp_dir / "runs",
                val_metrics_dir=exp_dir / "validation_metrics",
                planned_tasks={"BP": tracker_plan["BP"]},
                current_task="BP",
                active_training_tasks={"BP"},
            )
            self.assertGreater((exp_dir / "figures" / "final_qualities.png").stat().st_size, 10_000)
            self.assertGreater((exp_dir / "figures" / "phase2_optimization_progression.png").stat().st_size, 10_000)

    def test_phase1_and_phase2_auto_resume_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ef = {"BP": ["interpro", "taxid"], "DEEPLOC": []}
            p2_sig = build_phase2_experiment_signature(
                n_rounds=3,
                n_random_configs=16,
                plm_tag="esm2_150",
                plm_model="facebook/esm2_t30_150M_UR50D",
                test_perc=0.08,
                n_splits_param=5,
                opt_active_splits=[0, 4],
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
            p2_dir = root / "2026-12-15_10-00-00_phase2_incomplete"
            p2_dir.mkdir()
            (p2_dir / "experiment_config.json").write_text(
                json.dumps({"phase": 2, "planned_tasks": ["BP", "DEEPLOC"], "signature": p2_sig}),
                encoding="utf-8",
            )

            # Phase 2 finder finds it
            found_p2 = find_matching_incomplete_phase2_experiment(root, p2_sig, ["BP"])
            self.assertEqual(found_p2, p2_dir)

            # Phase 1 finder MUST NOT match a Phase 2 directory
            p1_sig = dict(p2_sig)
            p1_sig["phase"] = 1
            p1_sig["active_splits"] = [0, 4]
            self.assertIsNone(find_matching_incomplete_experiment(root, p1_sig, ["BP"]))

    def test_sort_round3_assignments_by_ia_freq(self) -> None:
        from proteo_prism.phase2_optimization import sort_round3_assignments_by_ia_freq

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stats_by_cid = {
                "bp_c00": {"ia_mean": 1.0, "freq_mean": 50.0},    # 50
                "bp_c01": {"ia_mean": 3.5, "freq_mean": 200.0},   # 700 (highest)
                "bp_c02": {"ia_mean": 2.0, "freq_mean": 120.0},   # 240 (second)
            }
            for cid, st in stats_by_cid.items():
                d = base / cid
                d.mkdir()
                (d / "meta.json").write_text(json.dumps({"cluster_stats": st}), encoding="utf-8")

            assignments = [{"cluster_id": c} for c in ["bp_c00", "bp_c01", "bp_c02"]]
            ordered = sort_round3_assignments_by_ia_freq(assignments, base, is_deeploc=False)
            self.assertEqual([a["cluster_id"] for a in ordered], ["bp_c01", "bp_c02", "bp_c00"])

            # DeepLoc is returned unchanged
            dl = [{"cluster_id": "deeploc_all"}]
            self.assertEqual(sort_round3_assignments_by_ia_freq(dl, base, is_deeploc=True), dl)


if __name__ == "__main__":
    unittest.main()

