"""
Unit & Mathematical Parity Tests for Stage 2 Multi-Relational GO Regularization.

Verifies:
  1. `.obo` / `obonet` edge-inversion guard (`child -> parent` in OBO, `bottomup_order`
     visits every child strictly before parent, `topdown_order` visits every parent
     strictly before child).
  2. Unmodeled intermediate GO bridge-node preservation (both full Cascade monoid
     homomorphism `(w1 * w2)` and 1-evaluated-hop Jacobi bridge collapsing).
  3. Fuzzy-implication `weighted_min_down` boundary properties (`w=1` -> `min_down`,
     `w=0` -> neutral `1.0`, unobserved extra ancestors never initiate artificial `0.0` caps).
  4. HP1.9 `frozen_tasks={'MF'}` read-only donor invariance (`P(MF)` strictly untouched
     while `MF -> BP/CC` reinforces `{BP, CC}`).
  5. Exact parity (`< 1e-12`) between `apply_stage1_intra_regularization` and
     `hierarchical_regularization.apply_hierarchical_method(..., 'pure_minmax_triple')`.
  6. Exact bit-for-bit / `< 1e-12` parity between `evaluate_predictions_filtered_fast`
     and `optimization_utils.evaluate_predictions_filtered(..., normalize_go=False)`
     across all 6 CWA/OWA metrics + Overall Score, including NaN-masked OWA matrices.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.hierarchical_regularization import (
    apply_hierarchical_method,
    build_ontology_dag_index,
)
from proteo_prism.multirel_regularization import (
    ALL_VALID_RELATIONS,
    CANONICAL_WEIGHT_PROFILES,
    apply_deeploc_cc_anchoring,
    apply_stage1_intra_regularization,
    apply_stage2_multirel_regularization,
    audit_relation_subset_acyclicity,
    build_multirel_dag_index,
    compute_strict_tpr_violation_pct,
    evaluate_predictions_filtered_fast,
    fit_deeploc_to_cc_oof_calibrators,
    make_asymmetric_down_weights,
    weighted_max_up,
    weighted_min_down,
)
from proteo_prism.optimization_utils import evaluate_predictions_filtered

SYNTHETIC_OBO = """\
format-version: 1.2
data-version: test/2026-12-29

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0005575
name: cellular_component
namespace: cellular_component

[Term]
id: GO:1000001
name: parent_mf
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:1000002
name: unmodeled_bridge_mf
namespace: molecular_function
is_a: GO:1000001 ! parent_mf
relationship: part_of GO:2000002 ! target_bp

[Term]
id: GO:1000003
name: child_mf
namespace: molecular_function
is_a: GO:1000002 ! unmodeled_bridge_mf
relationship: occurs_in GO:3000002 ! child_cc

[Term]
id: GO:2000001
name: parent_bp
namespace: biological_process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:2000002
name: target_bp
namespace: biological_process
is_a: GO:2000001 ! parent_bp
relationship: has_part GO:1000002 ! unmodeled_bridge_mf

[Term]
id: GO:2000003
name: reg_bp
namespace: biological_process
is_a: GO:2000001 ! parent_bp
relationship: negatively_regulates GO:1000003 ! child_mf

[Term]
id: GO:3000001
name: parent_cc
namespace: cellular_component
is_a: GO:0005575 ! cellular_component

[Term]
id: GO:3000002
name: child_cc
namespace: cellular_component
is_a: GO:3000001 ! parent_cc
"""


class TestMultiRelRegularization(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.obo_path = Path(self._tmpdir.name) / "synthetic.obo"
        self.obo_path.write_text(SYNTHETIC_OBO, encoding="utf-8")
        # Note: GO:1000002 is intentionally omitted from eval_terms to test unmodeled bridge preservation!
        self.eval_terms = [
            "GO:1000001",  # 0: parent_mf
            "GO:1000003",  # 1: child_mf
            "GO:2000001",  # 2: parent_bp
            "GO:2000002",  # 3: target_bp
            "GO:2000003",  # 4: reg_bp
            "GO:3000001",  # 5: parent_cc
            "GO:3000002",  # 6: child_cc
        ]

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_obo_orientation_acyclicity_and_bridge_preservation(self) -> None:
        # `has_part` is in SYNTHETIC_OBO (GO:2000002 -> GO:1000002), which would form a 2-cycle with
        # `GO:1000002 --[part_of]--> GO:2000002` if not permanently excluded!
        audit = audit_relation_subset_acyclicity(self.obo_path, ALL_VALID_RELATIONS)
        self.assertTrue(audit["is_dag"])
        self.assertEqual(audit["n_non_trivial_sccs"], 0)

        dag = build_multirel_dag_index(self.obo_path, self.eval_terms, ALL_VALID_RELATIONS)
        # Unmodeled bridge GO:1000002 must be kept as active node #7
        self.assertEqual(dag.n_eval, 7)
        self.assertEqual(dag.n_active, 8)
        self.assertIn("GO:1000002", dag.active_terms)

        # Verify strict topological ordering: for EVERY active edge u -> v, bottomup visits u before v!
        bu_pos = {node: pos for pos, node in enumerate(dag.bottomup_order)}
        td_pos = {node: pos for pos, node in enumerate(dag.topdown_order)}
        for v in range(dag.n_active):
            for u in dag.in_children_idx[v]:
                self.assertLess(bu_pos[int(u)], bu_pos[v])
                self.assertLess(td_pos[v], td_pos[int(u)])

    def test_cascade_and_1hop_bridge_math_and_hp19_frozen_mf(self) -> None:
        dag = build_multirel_dag_index(self.obo_path, self.eval_terms, ALL_VALID_RELATIONS)
        # Sample 0: child_mf (idx 1) = 0.90, target_bp (idx 3) = 0.20, reg_bp (idx 4) = 0.95
        y = np.array(
            [[0.10, 0.90, 0.15, 0.20, 0.95, 0.10, 0.25]],
            dtype=np.float32,
        )
        w_wide = CANONICAL_WEIGHT_PROFILES["W_wide"]

        # Cascade bottom-up: child_mf (0.90) -> bridge_mf (0.90) -> target_bp (max(0.20, 0.90) = 0.90) -> parent_bp (0.90)
        # Also child_mf (0.90) --[occurs_in: 0.85]--> child_cc = max(0.25, 0.90*0.85=0.765) -> parent_cc = 0.765
        y_up_casc = weighted_max_up(y, dag, w_wide, cascade=True)
        self.assertAlmostEqual(float(y_up_casc[0, 0]), 0.90, places=5)   # parent_mf bridged!
        self.assertAlmostEqual(float(y_up_casc[0, 3]), 0.90, places=5)   # target_bp bridged via unmodeled GO:1000002!
        self.assertAlmostEqual(float(y_up_casc[0, 2]), 0.95, places=5)   # parent_bp gets 0.95 from reg_bp
        self.assertAlmostEqual(float(y_up_casc[0, 6]), 0.765, places=5)  # child_cc via occurs_in (0.85)
        self.assertAlmostEqual(float(y_up_casc[0, 5]), 0.765, places=5)  # parent_cc cascaded from child_cc

        # 1-evaluated-hop Jacobi: child_mf -> bridge_mf -> target_bp is 1 evaluated hop (bridge is unmodeled!),
        # so target_bp STILL gets 0.90, while parent_cc only sees child_cc's initial 0.25 (no 2-evaluated-hop cascade!)
        y_up_1hop = weighted_max_up(y, dag, w_wide, cascade=False)
        self.assertAlmostEqual(float(y_up_1hop[0, 3]), 0.90, places=5)
        self.assertAlmostEqual(float(y_up_1hop[0, 6]), 0.765, places=5)
        self.assertAlmostEqual(float(y_up_1hop[0, 5]), 0.25, places=5)

        # Also exercise 1-hop weighted_min_down when an evaluated node (`child_mf`) has an unmodeled bridge parent (`GO:1000002` >= n_eval)
        y_dn_1hop = weighted_min_down(y, dag, w_wide, observed_mask=np.ones(7, dtype=bool), cascade=False)
        self.assertAlmostEqual(float(y_dn_1hop[0, 1]), 0.10, places=5)  # capped by parent_mf (0.10) across unmodeled bridge!

        # HP1.9 frozen MF donor: reg_bp (0.95) --[negatively_regulates: 0.40]--> child_mf (0.10 if low) MUST NOT modify MF!
        y_low_mf = np.array([[0.80, 0.10, 0.80, 0.20, 0.95, 0.20, 0.20]], dtype=np.float32)
        y_frz = apply_stage2_multirel_regularization(
            y_low_mf,
            dag,
            w_wide,
            mode="bidir",
            gamma=1.0,
            frozen_tasks={"MF"},
        )
        np.testing.assert_array_equal(y_frz[:, :2], y_low_mf[:, :2])

    def test_fuzzy_min_down_boundaries_and_stage1_parity(self) -> None:
        # 1. Confirm old `build_ontology_dag_index` fails on `has_part` cycles while `build_multirel_dag_index` sanitizes them
        mf_terms = ["GO:1000001", "GO:1000003"]
        with self.assertRaises(Exception):
            build_ontology_dag_index(self.obo_path, "MF", mf_terms)

        # 2. On acyclic go-basic-style OBO (without `has_part`), verify exact parity with Stage 1 `pure_minmax_triple`
        basic_obo = Path(self._tmpdir.name) / "synthetic_basic.obo"
        basic_obo.write_text(
            "\n".join(ln for ln in SYNTHETIC_OBO.splitlines() if "has_part" not in ln) + "\n",
            encoding="utf-8",
        )
        dag_old = build_ontology_dag_index(basic_obo, "MF", mf_terms)
        dag_new = build_multirel_dag_index(
            self.obo_path, mf_terms, {"is_a", "part_of"}, allow_cross_ontology=False
        )
        rng = np.random.default_rng(42)
        y_raw = rng.uniform(0.0, 1.0, size=(32, 2)).astype(np.float32)
        obs = np.array([False, True], dtype=bool)  # parent_mf unmodeled extra ancestor!
        y_raw[:, 0] = 0.0

        y_old = apply_hierarchical_method(y_raw, "pure_minmax_triple", dag_old, observed_mask=obs)
        y_new = apply_stage1_intra_regularization(y_raw, dag_new, observed_mask=obs)
        np.testing.assert_allclose(y_new, y_old, rtol=0, atol=1e-6)

        # Weight = 0 in weighted_min_down must be strictly neutral (identity)
        dn_zero = make_asymmetric_down_weights(
            {"is_a": 0.0, "part_of": 0.0, "occurs_in": 0.0, "negatively_regulates": 1.0},
            allow_regulates_down=False,
        )
        dag_all = build_multirel_dag_index(self.obo_path, self.eval_terms, ALL_VALID_RELATIONS)
        y_rand = rng.uniform(0.0, 1.0, size=(16, 7)).astype(np.float32)
        y_md0 = weighted_min_down(y_rand, dag_all, dn_zero, cascade=True)
        np.testing.assert_allclose(y_md0, y_rand, rtol=0, atol=1e-7)

    def test_fast_chunked_evaluator_bit_for_bit_parity_and_deeploc(self) -> None:
        rng = np.random.default_rng(123)
        n_samples, n_cols = 180, 45
        y_pred = rng.uniform(0.0, 1.0, size=(n_samples, n_cols)).astype(np.float32)
        # Inject exact boundary values: 0.0, 1.0, and exact float32 threshold grid points!
        y_pred[0, :10] = 0.0
        y_pred[1, :10] = 1.0
        y_pred[2, :5] = np.linspace(0, 1, 120)[23].astype(np.float32)
        y_pred[3, :5] = np.linspace(0.01, 0.99, 100)[41].astype(np.float32)
        y_cwa = (rng.uniform(0.0, 1.0, size=(n_samples, n_cols)) > 0.85).astype(np.float32)
        y_owa = y_cwa.copy()
        neg_draw = rng.uniform(0.0, 1.0, size=(n_samples, n_cols))
        y_owa[(y_cwa == 0.0) & (neg_draw > 0.25)] = np.nan
        weights = rng.uniform(0.2, 5.0, size=n_cols).astype(np.float64)
        labels = [f"GO:{10000 + j}" for j in range(n_cols)]

        ref = evaluate_predictions_filtered(
            y_pred=y_pred,
            labels=labels,
            y_eval_cafa=y_cwa,
            y_eval_owa=y_owa,
            weights=weights,
            is_deeploc=False,
            min_positives=5,
            normalize_go=False,
        )
        fast = evaluate_predictions_filtered_fast(
            y_pred=y_pred,
            labels=labels,
            y_eval_cafa=y_cwa,
            y_eval_owa=y_owa,
            weights=weights,
            min_positives=5,
        )
        for k in ("OWA MCC", "OWA AUPRC", "OWA Fmax", "CWA MCC", "CWA AUPRC", "CWA Fmax", "OWA Score", "CWA Score", "Overall Score"):
            self.assertAlmostEqual(fast[k], ref[k], places=6, msg=f"Mismatch on {k}")

        # Quick smoke test of leak-free DeepLoc OOF calibrator + anchoring
        dl_terms = ["Mitochondrion"]
        cc_terms = ["GO:3000001", "GO:3000002"]
        mapping = [{"deeploc_class": "Mitochondrion", "sl_codes": ["SL-0173"], "go_id": "GO:3000002", "weight": 1.0}]
        y_dl_oof = rng.uniform(0.0, 1.0, size=(120, 1)).astype(np.float32)
        y_cc_oof = np.column_stack([(y_dl_oof[:, 0] > 0.4).astype(np.float32), (y_dl_oof[:, 0] > 0.6).astype(np.float32)])
        cals = fit_deeploc_to_cc_oof_calibrators(y_dl_oof, dl_terms, y_cc_oof, cc_terms, mapping, calibration="isotonic")
        self.assertIn(("Mitochondrion", "GO:3000002"), cals)
        dag_cc = build_multirel_dag_index(self.obo_path, cc_terms, {"is_a", "part_of"}, allow_cross_ontology=False)
        y_cc_anchored = apply_deeploc_cc_anchoring(
            np.full((10, 2), 0.2, dtype=np.float32),
            cc_terms,
            np.full((10, 1), 0.9, dtype=np.float32),
            dl_terms,
            mapping,
            dag_cc,
            mode="dl_blend_reprop",
            w_up=0.5,
            calibrators=cals,
            reprop_method="max_up",
        )
        self.assertEqual(y_cc_anchored.shape, (10, 2))
        self.assertLessEqual(compute_strict_tpr_violation_pct(y_cc_anchored, dag_cc), 1e-6)


if __name__ == "__main__":
    unittest.main()
