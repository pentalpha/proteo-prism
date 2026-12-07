"""
`unittest` / `pytest` integration test suite verifying post-processed numerical parity
between `PyBoostGPUClusterMetaModel` (GPU `.joblib`) and `ONNXClusterMetaModel`
(CPU `.onnx`) on live ID-filtered PDDB 2 embeddings fetched from Hugging Face Hub.

Environment variable overrides (optional):
  - `PROTEO_PRISM_TEST_PROTEINS`: Comma/whitespace-separated UniProt IDs or path to `.txt` file
  - `PROTEO_PRISM_CLUSTER_DIR`: Explicit `<exp>/models/<cluster_id>` folder to test
  - `PROTEO_PRISM_EXPERIMENT_DIR`: Explicit `<exp>` folder (defaults to latest in `outputs/experiments/`)
  - `PROTEO_PRISM_MAX_CLUSTERS`: Max clusters to test from experiment (default `2` in unit test mode)
  - `PROTEO_PRISM_HF_REPO`: Override Hugging Face PDDB 2 embedding dataset repo
  - `PROTEO_PRISM_ATOL`: Absolute tolerance (default `1e-4`)
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.hf_pddb2 import DEFAULT_TEST_PROTEIN_IDS
from test_onnx_vs_gpu_metamodel import (
    _find_latest_experiment_dir,
    run_gpu_vs_onnx_parity_test,
)


def _resolve_env_proteins() -> list[str]:
    raw = os.environ.get("PROTEO_PRISM_TEST_PROTEINS", "").strip()
    if not raw:
        return list(DEFAULT_TEST_PROTEIN_IDS)
    cand_path = Path(raw)
    if cand_path.is_file():
        return [
            ln.strip()
            for ln in cand_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    return [tok for tok in re.split(r"[\s,]+", raw) if tok]


def _resolve_env_cluster_dirs() -> list[Path]:
    explicit_cluster = os.environ.get("PROTEO_PRISM_CLUSTER_DIR", "").strip()
    if explicit_cluster:
        return [Path(explicit_cluster).resolve()]

    explicit_exp = os.environ.get("PROTEO_PRISM_EXPERIMENT_DIR", "").strip()
    exp_dir = (
        Path(explicit_exp).resolve()
        if explicit_exp
        else _find_latest_experiment_dir(PROJECT_ROOT / "outputs" / "experiments")
    )
    max_clusters = int(os.environ.get("PROTEO_PRISM_MAX_CLUSTERS", "2"))
    dirs = [
        d
        for d in sorted((exp_dir / "models").iterdir(), key=lambda p: p.name)
        if d.is_dir() and any(d.glob("fold_*.joblib"))
    ]
    if max_clusters > 0:
        dirs = dirs[:max_clusters]
    return dirs


class TestONNXVsGPUMetaModelParity(unittest.TestCase):
    """Verify post-processed predictions of converted CPU ONNX meta-models match GPU Py-Boost."""

    def test_hf_filtered_embeddings_gpu_vs_onnx_postprocessed_parity(self) -> None:
        protein_ids = _resolve_env_proteins()
        cluster_dirs = _resolve_env_cluster_dirs()
        hf_repo = os.environ.get("PROTEO_PRISM_HF_REPO", "").strip() or None
        atol = float(os.environ.get("PROTEO_PRISM_ATOL", "1e-4"))
        rtol = float(os.environ.get("PROTEO_PRISM_RTOL", "1e-4"))

        emb_batch, results = run_gpu_vs_onnx_parity_test(
            protein_ids=protein_ids,
            cluster_model_dirs=cluster_dirs,
            use_temp_onnx_dir=True,
            reconvert_onnx=True,
            hf_repo_id=hf_repo,
            atol=atol,
            rtol=rtol,
        )

        self.assertGreater(emb_batch.n_proteins, 0)
        self.assertEqual(len(results), len(cluster_dirs))

        for res in results:
            self.assertTrue(res.passed, f"Parity failed for cluster {res.cluster_id}")
            self.assertLessEqual(res.ensemble_mean_metrics.max_abs_diff, atol)
            self.assertGreaterEqual(res.ensemble_mean_metrics.pearson_r, 0.99999)
            for sk, sm in res.per_split_metrics.items():
                self.assertTrue(sm.passed, f"Split parity failed for {res.cluster_id}:{sk}")
                self.assertLessEqual(sm.max_abs_diff, atol)
            if res.go_postprocessed_metrics is not None:
                self.assertTrue(
                    res.go_postprocessed_metrics.passed,
                    f"GO post-processing parity failed for {res.cluster_id}",
                )
                self.assertLessEqual(res.go_postprocessed_metrics.max_abs_diff, atol)


if __name__ == "__main__":
    unittest.main(verbosity=2)
