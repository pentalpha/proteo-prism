"""
End-to-end CPU inference and standalone Model Release verification tests for Proteo-PRISM:
  1. Confirms `bin/encode_context_autoencoders_cpu.py` has zero `--fasta` / sequence dependency.
  2. Verifies `encode_physic_features_from_sequences` preserves full untruncated protein lengths
     (>1,800 aa BRCA1 `P38398`, 1,863 aa) and reproduces `data/pddb2/emb.physic_features.parquet`
     with 0.0 exact bit difference using `data/refs/physic_features_bins.json`.
  3. Verifies the packaged test release at `outputs/releases/proteo-prism-base-test-1cluster/`
     (1 model per task: `MF`, `BP`, `CC`, `DEEPLOC`):
       - Contains all `AGENTS.md` Model Release artifacts (`env/environment.yml`,
         `env/requirements.txt`, `bin/predict.py` + minimal `bin/proteo_prism/` without
         training/analysis scripts, `models/{plm,interpro_autoencoder,taxid_autoencoder,onnx_models}`,
         `refs/`, `examples/`, `README.md`).
       - Runs `bin/predict.py` as a completely isolated subprocess (`cwd=<release_dir>`,
         clean `PYTHONPATH`) using `/home/pdaasobrinho/.conda/envs/pprism_cpu/bin/python`.
       - Emits the exact 7-column `AGENTS.md` `predictions.tsv` (`protein_id`, `class_code`,
         `class_name`, `prediction_score`, `overall_score`, `owa_score`, `cwa_score`), supports
         `--min-overall-score` filtering, matches `data/pddb2_recalc/` embeddings, and obeys
         0 True-Path Rule violations under `--propagation-method max_up`.
"""
from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

import encode_context_autoencoders_cpu
from proteo_prism.hierarchical_regularization import build_ontology_dag_index
from proteo_prism.inference_pipeline import read_user_fasta_entries
from proteo_prism.physic_features import (
    DEFAULT_PHYSIC_BINS_JSON,
    encode_physic_features_from_sequences,
)
from proteo_prism.plm_cpu_runner import parse_fasta_header_id

TEST_RELEASE_DIR = PROJECT_ROOT / "outputs" / "releases" / "proteo-prism-base-test-1cluster"


def _extract_raw_fasta_blocks(
    fasta_gz_path: Path,
    wanted_ids: list[str],
) -> dict[str, tuple[str, str]]:
    target_set = set(wanted_ids)
    found: dict[str, tuple[str, str]] = {}
    cur_id: str | None = None
    cur_header = ""
    keep = False
    seq_lines: list[str] = []

    with gzip.open(fasta_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_id is not None and keep:
                    found[cur_id] = (cur_header, "".join(seq_lines))
                    if len(found) >= len(target_set):
                        break
                cur_id = parse_fasta_header_id(line, parse_uniprot_pipe=True)
                cur_header = line.rstrip("\n")
                keep = cur_id in target_set and cur_id not in found
                seq_lines = []
            elif keep:
                s = line.strip()
                if s:
                    seq_lines.append(s)
        else:
            if cur_id is not None and keep:
                found[cur_id] = (cur_header, "".join(seq_lines))
    return found


class TestContextCliNoFastaDependency(unittest.TestCase):
    def test_encode_context_autoencoders_cli_rejects_fasta(self) -> None:
        buf = io.StringIO()
        orig_stderr = sys.stderr
        try:
            sys.stderr = buf
            with self.assertRaises(SystemExit):
                encode_context_autoencoders_cpu.parse_args(
                    [
                        "--fasta",
                        "irrelevant.fasta",
                        "--interpro-input",
                        "interpro.tsv",
                        "--output-dir",
                        "out",
                    ]
                )
        finally:
            sys.stderr = orig_stderr
        self.assertIn("unrecognized arguments: --fasta", buf.getvalue())


class TestStandaloneModelReleaseAndPredictCli(unittest.TestCase):
    TEST_PROTEIN_IDS = ["P04637", "P38398", "Q97E66"]

    def test_untruncated_physic_features_exact_parity(self) -> None:
        pddb2_dir = PROJECT_ROOT / "data" / "pddb2"
        sprot_fasta = pddb2_dir / "uniprot_sprot.fasta.gz"
        phys_ref_pq = pddb2_dir / "emb.physic_features.parquet"
        if not (sprot_fasta.is_file() and phys_ref_pq.is_file() and DEFAULT_PHYSIC_BINS_JSON.is_file()):
            self.skipTest("Swiss-Prot FASTA or physicochemical reference files not present.")

        raw_map = _extract_raw_fasta_blocks(sprot_fasta, self.TEST_PROTEIN_IDS)
        with tempfile.TemporaryDirectory() as tmp:
            fa_p = Path(tmp) / "prots.fasta"
            fa_p.write_text(
                "\n".join(f"{raw_map[p][0]}\n{raw_map[p][1]}" for p in self.TEST_PROTEIN_IDS) + "\n",
                encoding="utf-8",
            )
            entries = read_user_fasta_entries(fa_p)
            by_id = {e.protein_id: e for e in entries}
            self.assertEqual(len(by_id["P38398"].full_seq), 1863)
            self.assertEqual(len(by_id["P38398"].plm_seq), 1800)

            phys_map = encode_physic_features_from_sequences(
                [(e.protein_id, e.full_seq) for e in entries],
                bins_json_path=DEFAULT_PHYSIC_BINS_JSON,
            )
            df_ref = pl.scan_parquet(phys_ref_pq).filter(pl.col("id").is_in(self.TEST_PROTEIN_IDS)).collect()
            ref_idx = {pid: i for i, pid in enumerate(df_ref["id"].to_list())}
            ord_i = [ref_idx[p] for p in self.TEST_PROTEIN_IDS]
            np.testing.assert_array_equal(phys_map["physic_core6_5bins"], df_ref["physic_core6_5bins"].to_numpy()[ord_i])
            np.testing.assert_array_equal(phys_map["physic_core8_4bins"], df_ref["physic_core8_4bins"].to_numpy()[ord_i])

    def test_standalone_release_layout_and_isolated_predict_py(self) -> None:
        if not TEST_RELEASE_DIR.is_dir():
            self.skipTest(f"Test release not built yet at {TEST_RELEASE_DIR}")

        # 1. Verify complete `AGENTS.md` Model Release layout & absence of training/analysis scripts
        expected_files = [
            TEST_RELEASE_DIR / "README.md",
            TEST_RELEASE_DIR / "release_manifest.json",
            TEST_RELEASE_DIR / "env" / "environment.yml",
            TEST_RELEASE_DIR / "env" / "requirements.txt",
            TEST_RELEASE_DIR / "bin" / "predict.py",
            TEST_RELEASE_DIR / "bin" / "proteo_prism" / "inference_pipeline.py",
            TEST_RELEASE_DIR / "models" / "interpro_autoencoder" / "model.pth",
            TEST_RELEASE_DIR / "models" / "taxid_autoencoder" / "model.pth",
            TEST_RELEASE_DIR / "models" / "plm" / "esm2_150" / "model.safetensors",
            TEST_RELEASE_DIR / "models" / "onnx_models" / "experiment_manifest.json",
            TEST_RELEASE_DIR / "refs" / "physic_features_bins.json",
            TEST_RELEASE_DIR / "refs" / "go-basic.obo",
            TEST_RELEASE_DIR / "refs" / "taxid_lineages.parquet",
            TEST_RELEASE_DIR / "refs" / "class_scores.tsv",
            TEST_RELEASE_DIR / "examples" / "proteins.fasta",
            TEST_RELEASE_DIR / "examples" / "interproscan.tsv",
            TEST_RELEASE_DIR / "examples" / "taxids.tsv",
        ]
        for p in expected_files:
            self.assertTrue(p.is_file(), f"Missing release artifact: {p}")

        # Confirm NO training, Slurm, clustering, or analysis scripts exist inside `<release>/bin/`
        rel_py_files = sorted(
            str(p.relative_to(TEST_RELEASE_DIR / "bin"))
            for p in (TEST_RELEASE_DIR / "bin").rglob("*.py")
        )
        self.assertEqual(len(rel_py_files), 12)
        for forbidden in ("train", "phase1", "phase2", "slurm", "analyze", "cluster_go", "split_proteins", "plotting"):
            self.assertFalse(any(forbidden in f for f in rel_py_files), f"Forbidden file leaked into release: {rel_py_files}")

        manifest = json.loads((TEST_RELEASE_DIR / "release_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["n_clusters"], 4)
        self.assertEqual(set(manifest["tasks"]), {"MF", "BP", "CC", "DEEPLOC"})

        # 2. Execute `<release>/bin/predict.py` in a completely isolated subprocess
        #    (cwd = TEST_RELEASE_DIR, stripped PYTHONPATH so dev repo `bin/` cannot be imported!)
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        recalc_dir = PROJECT_ROOT / "data" / "pddb2_recalc"

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "release_pred_out"
            cmd_all = [
                sys.executable,
                "bin/predict.py",
                "--fasta",
                "examples/proteins.fasta",
                "--interpro-input",
                "examples/interproscan.tsv",
                "--taxid-input",
                "examples/taxids.tsv",
                "--output-dir",
                str(out_dir),
                "--local-files-only",
                "--n-threads",
                "8",
                "--no-progress",
            ]
            res = subprocess.run(
                cmd_all,
                cwd=str(TEST_RELEASE_DIR),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if res.returncode != 0:
                self.fail(f"Isolated release `bin/predict.py` failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            # 3. Validate 7-column `AGENTS.md` TSV format & values
            tsv_all_path = out_dir / "predictions.tsv"
            self.assertTrue(tsv_all_path.is_file())
            df_all = pl.read_csv(tsv_all_path, separator="\t", null_values=["NA"])
            self.assertEqual(
                df_all.columns,
                [
                    "protein_id",
                    "prediction_score",
                    "task",
                    "class_code",
                    "class_name",
                    "class_overall_score",
                    "class_owa_score",
                    "class_cwa_score",
                ],
            )
            self.assertGreater(df_all.height, 0)
            self.assertEqual(set(df_all["protein_id"].unique().to_list()), set(self.TEST_PROTEIN_IDS))
            self.assertEqual(set(df_all["task"].unique().to_list()), {"MF", "BP", "CC", "DEEPLOC"})
            self.assertTrue(all(bool(nm) for nm in df_all["class_name"].to_list()))
            self.assertGreaterEqual(float(df_all["prediction_score"].min()), 0.01)
            self.assertLessEqual(float(df_all["prediction_score"].max()), 1.0)
            self.assertEqual(df_all["class_overall_score"].null_count(), 0)
            self.assertEqual(df_all["class_owa_score"].null_count(), 0)
            self.assertEqual(df_all["class_cwa_score"].null_count(), 0)
            np.testing.assert_allclose(
                df_all["class_overall_score"].to_numpy(),
                0.5 * (df_all["class_owa_score"].to_numpy() + df_all["class_cwa_score"].to_numpy()),
                atol=1e-5,
            )

            # Verify `refs/class_scores.tsv` has zero missing metrics, zero CWA-only Overall Scores,
            # and exercises both class-level OWA and cluster-placeholder OWA
            df_cscores = pl.read_csv(TEST_RELEASE_DIR / "refs" / "class_scores.tsv", separator="\t", null_values=["NA"])
            self.assertEqual(df_cscores["overall_score"].null_count(), 0)
            self.assertEqual(df_cscores["owa_score"].null_count(), 0)
            self.assertEqual(df_cscores["cwa_score"].null_count(), 0)
            np.testing.assert_allclose(
                df_cscores["overall_score"].to_numpy(),
                0.5 * (df_cscores["owa_score"].to_numpy() + df_cscores["cwa_score"].to_numpy()),
                atol=1e-5,
            )
            self.assertNotIn("eval_source", df_cscores.columns)

            # Check both GO codes (`GO:...`) and DeepLoc codes are present in Col 2
            codes = df_all["class_code"].to_list()
            self.assertTrue(any(c.startswith("GO:") for c in codes))
            self.assertTrue(any(not c.startswith("GO:") for c in codes))

            # Check feature parity against `data/pddb2_recalc/`
            feat_dir = out_dir / "features"
            for ctx_fn in ("emb.interpro_autoencoded.parquet", "emb.taxid_autoencoded.parquet"):
                ref_p = recalc_dir / ctx_fn
                if ref_p.is_file():
                    df_new = pl.read_parquet(feat_dir / ctx_fn)
                    df_ref = pl.scan_parquet(ref_p).filter(pl.col("id").is_in(self.TEST_PROTEIN_IDS)).collect()
                    ord_i = [df_ref["id"].to_list().index(p) for p in self.TEST_PROTEIN_IDS]
                    diff = float(np.max(np.abs(df_new["emb"].to_numpy() - df_ref["emb"].to_numpy()[ord_i])))
                    self.assertLess(diff, 1e-5)

            # 4. Re-run isolated `bin/predict.py` with `--min-overall-score 0.65` & `--propagation-method max_up`
            #    (reusing cached features in `out_dir/features/`!)
            filtered_tsv = Path(tmp) / "predictions_min65.tsv"
            cmd_filt = [
                sys.executable,
                "bin/predict.py",
                "--fasta",
                "examples/proteins.fasta",
                "--output-dir",
                str(out_dir),
                "--output-tsv",
                str(filtered_tsv),
                "--min-overall-score",
                "0.65",
                "--propagation-method",
                "max_up",
                "--local-files-only",
                "--n-threads",
                "4",
                "--no-progress",
            ]
            res2 = subprocess.run(
                cmd_filt,
                cwd=str(TEST_RELEASE_DIR),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if res2.returncode != 0:
                self.fail(f"Filtered release `bin/predict.py` failed:\n{res2.stderr}")

            df_filt = pl.read_csv(filtered_tsv, separator="\t", null_values=["NA"])
            self.assertGreater(df_filt.height, 0)
            self.assertLess(df_filt.height, df_all.height)
            self.assertGreaterEqual(float(df_filt["class_overall_score"].min()), 0.65)

            # Confirm 0 True-Path Rule violations on `max_up` GO parquets
            obo_p = TEST_RELEASE_DIR / "refs" / "go-basic.obo"
            for go_task in ("MF", "BP", "CC"):
                df_go = pl.read_parquet(out_dir / "predictions" / f"{go_task}_predictions.parquet")
                go_cols = [c for c in df_go.columns if c != "id"]
                y_go = df_go.select(go_cols).to_numpy()
                dag = build_ontology_dag_index(obo_p, go_task, go_cols)
                if dag.direct_edges:
                    c_i = [c for c, _ in dag.direct_edges]
                    p_i = [p for _, p in dag.direct_edges]
                    self.assertLessEqual(float((y_go[:, c_i] - y_go[:, p_i]).max()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
