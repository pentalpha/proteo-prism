"""Unit tests for pure GO hierarchical regularization methods and single-column OOF quality filtering."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from eval_hierarchical_regularization import (
    build_or_load_unified_task_test_preds,
)
from proteo_prism.hierarchical_regularization import (
    PURE_HIERARCHICAL_METHODS,
    OntologyDAGIndex,
    apply_hierarchical_method,
    compute_per_column_oof_quality,
    compute_tpr_violation_rate,
)


def _diamond_dag() -> OntologyDAGIndex:
    """
    4-node diamond GO DAG:
        0 (root)
       / \\
      1   2
       \\ /
        3 (leaf)
    """
    return OntologyDAGIndex(
        ontology="MF",
        terms=("GO:0000000", "GO:0000001", "GO:0000002", "GO:0000003"),
        topdown_indices=(0, 1, 2, 3),
        bottomup_indices=(3, 2, 1, 0),
        parents_by_idx=(
            (),          # 0: root
            (0,),        # 1: parent 0
            (0,),        # 2: parent 0
            (0, 1, 2),   # 3: ancestors 0, 1, 2
        ),
        children_by_idx=(
            (1, 2, 3),   # 0: descendants 1, 2, 3
            (3,),        # 1: child 3
            (3,),        # 2: child 3
            (),          # 3: leaf
        ),
        direct_edges=((1, 0), (2, 0), (3, 0), (3, 1), (3, 2)),
    )


class TestHierarchicalRegularization(unittest.TestCase):
    def test_all_pure_methods_on_diamond_dag(self) -> None:
        dag = _diamond_dag()
        # Sample 0 violates TPR: leaf 3 (0.9) > parent 1 (0.4) and root 0 (0.5)
        # Sample 1 has zero root (0.0) with positive child 2 (0.6) to test `cafa_fill`
        y_raw = np.array(
            [
                [0.50, 0.40, 0.80, 0.90],
                [0.00, 0.20, 0.60, 0.10],
            ],
            dtype=np.float32,
        )
        self.assertGreater(compute_tpr_violation_rate(y_raw, dag), 0.0)

        # `max_up` guarantees 0% TPR violations and raises ancestors to max descendant
        y_max = apply_hierarchical_method(y_raw, "max_up", dag)
        self.assertEqual(compute_tpr_violation_rate(y_max, dag), 0.0)
        np.testing.assert_allclose(y_max[0], [0.90, 0.90, 0.90, 0.90], atol=1e-6)
        np.testing.assert_allclose(y_max[1], [0.60, 0.20, 0.60, 0.10], atol=1e-6)

        # `min_down` guarantees 0% TPR violations and caps descendants at min ancestor
        y_min = apply_hierarchical_method(y_raw, "min_down", dag)
        self.assertEqual(compute_tpr_violation_rate(y_min, dag), 0.0)
        np.testing.assert_allclose(y_min[0], [0.50, 0.40, 0.50, 0.40], atol=1e-6)
        np.testing.assert_allclose(y_min[1], [0.00, 0.00, 0.00, 0.00], atol=1e-6)

        # `cafa_fill` fills ONLY exact zeros (sample 1 root 0.0 -> 0.6) and leaves non-zeros intact
        y_fill = apply_hierarchical_method(y_raw, "cafa_fill", dag)
        np.testing.assert_allclose(y_fill[0], y_raw[0], atol=1e-6)
        np.testing.assert_allclose(y_fill[1], [0.60, 0.20, 0.60, 0.10], atol=1e-6)

        # `cafa6_postproc_lr01` = 0.90*raw + 0.05*max_up + 0.05*min_down
        y_lr01 = apply_hierarchical_method(y_raw, "cafa6_postproc_lr01", dag)
        np.testing.assert_allclose(y_lr01, 0.90 * y_raw + 0.05 * y_max + 0.05 * y_min, atol=1e-6)

        # `pure_minmax_triple` = (raw + max_up + min_down) / 3
        y_tri = apply_hierarchical_method(y_raw, "pure_minmax_triple", dag)
        np.testing.assert_allclose(y_tri, (y_raw + y_max + y_min) / 3.0, atol=1e-6)

        # Every pure method returns finite probabilities in [0, 1] with exact shape
        for m in PURE_HIERARCHICAL_METHODS:
            out = apply_hierarchical_method(y_raw, m, dag)
            self.assertEqual(out.shape, y_raw.shape)
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertTrue(np.all((out >= -1e-6) & (out <= 1.0 + 1e-6)))

        # Flat task (`dag=None`, e.g. DeepLoc) is an identity pass for every method
        for m in PURE_HIERARCHICAL_METHODS:
            out_dl = apply_hierarchical_method(y_raw, m, None)
            np.testing.assert_allclose(out_dl, y_raw, atol=1e-6)

    def test_unpredicted_ancestor_observed_mask_behavior(self) -> None:
        dag = _diamond_dag()
        # Node 0 (root ancestor) is UNPREDICTED (0.0, observed=False); nodes 1,2,3 are predicted
        y_in = np.array([[0.0, 0.40, 0.80, 0.90]], dtype=np.float32)
        obs = np.array([False, True, True, True], dtype=bool)

        # `max_up` & `cafa_fill` must populate the unpredicted ancestor 0 with 0.90
        y_max = apply_hierarchical_method(y_in, "max_up", dag, observed_mask=obs)
        self.assertAlmostEqual(float(y_max[0, 0]), 0.90, places=6)

        y_fill = apply_hierarchical_method(y_in, "cafa_fill", dag, observed_mask=obs)
        np.testing.assert_allclose(y_fill[0], [0.90, 0.40, 0.80, 0.90], atol=1e-6)

        # `min_down` MUST NOT crush predicted children 1, 2, 3 to 0.0 just because ancestor 0 is unpredicted!
        # Node 3's observed parents are 1 (0.40) and 2 (0.80), so node 3 is capped at 0.40, while 1 & 2 stay intact.
        y_min = apply_hierarchical_method(y_in, "min_down", dag, observed_mask=obs)
        np.testing.assert_allclose(y_min[0], [0.0, 0.40, 0.80, 0.40], atol=1e-6)

        # Blend methods (`pure_minmax_triple`, `hybrid_damped_triple`, `simultaneous_1step`) MUST give
        # unpredicted ancestor 0 the FULL unattenuated upward max (0.90), NOT 0.90/3 or 0.90/2!
        for m in ("pure_minmax_triple", "hybrid_damped_triple", "simultaneous_1step"):
            y_b = apply_hierarchical_method(y_in, m, dag, observed_mask=obs)
            self.assertAlmostEqual(float(y_b[0, 0]), 0.90, places=6)

    def test_single_column_oof_quality_is_finite_and_ranks_columns(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        # Col 0: strong signal; Col 1: weak/random signal; Col 2: too few positives (<5)
        y_true = np.zeros((n, 3), dtype=np.float32)
        y_true[:40, 0] = 1.0
        y_true[:40, 1] = 1.0
        y_true[:2, 2] = 1.0

        y_pred = rng.uniform(0.0, 0.3, size=(n, 3)).astype(np.float32)
        y_pred[:40, 0] = rng.uniform(0.75, 0.99, size=40).astype(np.float32)  # strong
        y_pred[:, 1] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)      # noise

        q = compute_per_column_oof_quality(y_pred, y_true, min_positives=5)
        self.assertGreater(q["quality_score"][0], 0.90)
        self.assertLess(q["quality_score"][1], 0.35)
        self.assertTrue(np.isnan(q["quality_score"][2]))

    def test_unified_task_test_preds_creation_and_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp_dir = root / "exp"
            preds_dir = exp_dir / "predictions"
            preds_dir.mkdir(parents=True)
            targets_base = root / "targets"
            unified_dir = root / "unified"

            te_ids = [f"P{i:02d}" for i in range(10)]
            va_ids = [f"V{i:02d}" for i in range(12)]

            def _make_cluster(cid: str, terms: list[str], seed: int) -> None:
                rng = np.random.default_rng(seed)
                n_t = len(terms)
                t_dir = targets_base / cid
                t_dir.mkdir(parents=True)
                (t_dir / "meta.json").write_text(
                    json.dumps({"terms": terms, "weights": [1.0] * n_t}),
                    encoding="utf-8",
                )
                te_pred = rng.uniform(0.0, 1.0, size=(len(te_ids), n_t)).astype(np.float32)
                te_cwa = np.zeros((len(te_ids), n_t), dtype=np.float32)
                te_cwa[:5, :] = 1.0
                pl.DataFrame(
                    {
                        "id": pl.Series("id", te_ids, dtype=pl.String),
                        "ensemble_mean": pl.Series("ensemble_mean", te_pred, dtype=pl.Array(pl.Float32, n_t)),
                    }
                ).write_parquet(preds_dir / f"{cid}_test_preds.parquet")
                pl.DataFrame(
                    {
                        "id": pl.Series("id", te_ids, dtype=pl.String),
                        "y_cwa": pl.Series("y_cwa", te_cwa, dtype=pl.Array(pl.Float32, n_t)),
                        "y_owa": pl.Series("y_owa", te_cwa, dtype=pl.Array(pl.Float32, n_t)),
                        "y_soft": pl.Series("y_soft", te_cwa, dtype=pl.Array(pl.Float32, n_t)),
                    }
                ).write_parquet(t_dir / "test_targets.parquet")

                va_pred = rng.uniform(0.0, 1.0, size=(len(va_ids), n_t)).astype(np.float32)
                va_cwa = np.zeros((len(va_ids), n_t), dtype=np.float32)
                va_cwa[:6, :] = 1.0
                pl.DataFrame(
                    {
                        "id": pl.Series("id", va_ids, dtype=pl.String),
                        "val_split_id": pl.Series("val_split_id", [0] * len(va_ids), dtype=pl.Int32),
                        "oof_pred": pl.Series("oof_pred", va_pred, dtype=pl.Array(pl.Float32, n_t)),
                    }
                ).write_parquet(preds_dir / f"{cid}_val_preds.parquet")
                pl.DataFrame(
                    {
                        "id": pl.Series("id", va_ids, dtype=pl.String),
                        "y_cwa": pl.Series("y_cwa", va_cwa, dtype=pl.Array(pl.Float32, n_t)),
                        "y_owa": pl.Series("y_owa", va_cwa, dtype=pl.Array(pl.Float32, n_t)),
                        "y_soft": pl.Series("y_soft", va_cwa, dtype=pl.Array(pl.Float32, n_t)),
                    }
                ).write_parquet(t_dir / "fold_0_val_targets.parquet")

            _make_cluster("mf_001", ["GO:0000001", "GO:0000002"], seed=1)
            pq1, meta1, td1, rebuilt1 = build_or_load_unified_task_test_preds(
                exp_dir=exp_dir,
                exp_name="exp",
                task_upper="MF",
                cluster_ids=["mf_001"],
                go_targets_base=targets_base,
                unified_dir=unified_dir,
                n_splits=1,
                min_eval_positives=5,
            )
            self.assertTrue(rebuilt1)
            self.assertTrue(pq1.is_file() and meta1.is_file())
            self.assertEqual(td1["terms"], ["GO:0000001", "GO:0000002"])
            self.assertEqual(td1["y_test_pred"].shape, (10, 2))

            # Second call with same completed clusters reuses cached unified parquet
            _, _, td2, rebuilt2 = build_or_load_unified_task_test_preds(
                exp_dir=exp_dir,
                exp_name="exp",
                task_upper="MF",
                cluster_ids=["mf_001"],
                go_targets_base=targets_base,
                unified_dir=unified_dir,
                n_splits=1,
                min_eval_positives=5,
            )
            self.assertFalse(rebuilt2)
            np.testing.assert_allclose(td2["y_test_pred"], td1["y_test_pred"], atol=1e-6)

            # New cluster arrives -> automatically regenerates unified file with all categories
            _make_cluster("mf_002", ["GO:0000003"], seed=2)
            _, _, td3, rebuilt3 = build_or_load_unified_task_test_preds(
                exp_dir=exp_dir,
                exp_name="exp",
                task_upper="MF",
                cluster_ids=["mf_001", "mf_002"],
                go_targets_base=targets_base,
                unified_dir=unified_dir,
                n_splits=1,
                min_eval_positives=5,
            )
            self.assertTrue(rebuilt3)
            self.assertEqual(td3["terms"], ["GO:0000001", "GO:0000002", "GO:0000003"])
            self.assertEqual(td3["y_test_pred"].shape, (10, 3))


if __name__ == "__main__":
    unittest.main()
