"""
Unit and CPU numerical parity tests for `proteo_prism.plm_cpu_runner` and
`bin/extract_plm_embeddings_cpu.py`.

Covers:
  1. PDDB 2 FASTA header parsing, subset selection, and `max_protein_len=1800`
     N+C terminal cutting (`seq[:900] + seq[-900:]`).
  2. Exact pooling mathematics (`mean`, `max`, `std`, `_pagerank`, `parti_pooling`).
  3. Real CPU extraction & numerical parity of `esm2_150` against reference
     `data/pddb2/esm2_150.{mean,parti,std,max}.parquet` (including a >1800-aa protein)
     plus seamless downstream loading via `predict_onnx_metamodel._load_poolings_from_pddb2_dir`.
  4. Real CPU extraction & Parquet schema verification of `ankh2_large`
     (`ElnaggarLab/ankh2-ext2`) across all 4 canonical poolings (`1536` dims).
"""
from __future__ import annotations

import gzip
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = PROJECT_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from extract_plm_embeddings_cpu import main as cli_main
from predict_onnx_metamodel import _load_poolings_from_pddb2_dir
from recalc_split_plm_embeddings_cpu import _validate_cpu_only_partition
from proteo_prism.plm_cpu_runner import (
    DEFAULT_MODELS_DIR,
    DEFAULT_POOLINGS,
    _is_local_model_complete,
    _pagerank,
    batch_by_tokens,
    extract_fasta_to_pddb2_parquets,
    load_cpu_plm,
    max_pooling,
    mean_pooling,
    parse_fasta_header_id,
    parti_pooling,
    partition_by_max_len_weight,
    read_and_prepare_fasta,
    resolve_plm_spec,
    std_pooling,
    truncate_sequence_pddb2,
)


class TestPLMCPURunnerUnit(unittest.TestCase):
    def test_header_parsing_and_pddb2_truncation(self) -> None:
        self.assertEqual(
            parse_fasta_header_id(">sp|P04637|P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens"),
            "P04637",
        )
        self.assertEqual(
            parse_fasta_header_id(">tr|A0A024RBG1|A0A024RBG1_HUMAN Diphosphoinositol"),
            "A0A024RBG1",
        )
        self.assertEqual(
            parse_fasta_header_id(">my_custom_protein_01 synthetic test sequence"),
            "my_custom_protein_01",
        )

        # Sequence <= 1800 untouched (besides whitespace / trailing '*' removal)
        short = "ACDEFGHIKLMNPQRSTVWY*\n"
        self.assertEqual(truncate_sequence_pddb2(short, max_protein_len=1800), "ACDEFGHIKLMNPQRSTVWY")

        # Sequence > 1800 uses exact PDDB 2 N-half (900) + C-half (900), NOT seq[:1800]
        n_part = "A" * 900
        mid_part = "C" * 250
        c_part = "W" * 900
        long_seq = n_part + mid_part + c_part
        cut = truncate_sequence_pddb2(long_seq, max_protein_len=1800)
        self.assertEqual(len(cut), 1800)
        self.assertEqual(cut, n_part + c_part)

    def test_read_and_prepare_fasta_subset_and_gzip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "sample.fasta.gz"
            content = (
                ">sp|P00001|PROT1_HUMAN\nMKTIIALSYIFCLVFA\n"
                ">sp|P00002|PROT2_HUMAN\n" + ("A" * 950) + ("G" * 100) + ("Y" * 950) + "\n"
                ">user_p3 custom protein\nACDEFGHIK\n"
            )
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                fh.write(content)

            subset = read_and_prepare_fasta(
                gz_path,
                protein_ids=["P00002", "user_p3"],
                max_protein_len=1800,
            )
            self.assertEqual([pid for pid, _ in subset], ["P00002", "user_p3"])
            self.assertEqual(len(subset[0][1]), 1800)
            self.assertEqual(subset[0][1], ("A" * 900) + ("Y" * 900))
            self.assertEqual(subset[1][1], "ACDEFGHIK")

    def test_poolings_and_pagerank_math(self) -> None:
        rng = np.random.default_rng(42)
        x1 = rng.standard_normal((12, 8)).astype(np.float32)
        x2 = rng.standard_normal((7, 8)).astype(np.float32)

        a1 = rng.uniform(0.0, 1.0, size=(12, 12)).astype(np.float32)
        # Include a dangling row (all zeros) in a2 to verify dangling-node uniform redistribution
        a2 = rng.uniform(0.0, 1.0, size=(7, 7)).astype(np.float32)
        a2[3, :] = 0.0

        w1 = _pagerank(a1)
        w2 = _pagerank(a2)
        self.assertAlmostEqual(float(w1.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(w2.sum()), 1.0, places=12)
        self.assertTrue(np.all(w2 > 0.0))

        m = mean_pooling([x1, x2])
        mx = max_pooling([x1, x2])
        sd = std_pooling([x1, x2])
        pt = parti_pooling([x1, x2], [a1, a2])

        np.testing.assert_allclose(m[0], x1.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(mx[1], x2.max(axis=0), rtol=1e-6)
        np.testing.assert_allclose(sd[0], x1.std(axis=0), rtol=1e-6)
        np.testing.assert_allclose(pt[0], w1 @ x1, rtol=1e-6)
        np.testing.assert_allclose(pt[1], w2 @ x2, rtol=1e-6)

    def test_registry_and_token_batching(self) -> None:
        self.assertEqual(resolve_plm_spec("esm2").plm_tag, "esm2_150")
        self.assertEqual(resolve_plm_spec("facebook/esm2_t30_150M_UR50D").plm_tag, "esm2_150")
        self.assertEqual(resolve_plm_spec("ankh2").plm_tag, "ankh2_large")
        self.assertEqual(resolve_plm_spec("ElnaggarLab/ankh2-ext2").plm_tag, "ankh2_large")
        with self.assertRaises(ValueError):
            resolve_plm_spec("Profluent-Bio/E1-150m")

        seqs = ["A" * 500, "C" * 500, "G" * 1200]
        batches = batch_by_tokens(seqs, max_tokens_per_batch=1800, use_padding=True)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 2)
        self.assertEqual(len(batches[1]), 1)

    def test_time_based_partial_checkpoint_and_resume(self) -> None:
        from proteo_prism.plm_cpu_runner import BaseCPUPLM, PLMSpec
        from recalc_split_plm_embeddings_cpu import (
            load_partial_checkpoint,
            save_partial_checkpoint,
        )

        class StubPLM(BaseCPUPLM):
            calls = 0

            def extract_batch(self, seqs, need_attentions=True):
                StubPLM.calls += 1
                embs, attns = [], []
                for s in seqs:
                    rng = np.random.default_rng(abs(hash(s)) % (2**32))
                    embs.append(rng.standard_normal((len(s), 8)).astype(np.float32))
                    attns.append(rng.uniform(0, 1, (len(s), len(s))).astype(np.float32))
                return embs, attns

        spec = PLMSpec(plm_tag="stub", hf_repo_id="stub/stub", family="ESM2", hidden_dim=8)
        plm = StubPLM(spec, Path("."), n_threads=1)
        pools = ("parti", "std", "max")
        useq = ["A" * n + "W" * i for i, n in enumerate((5, 9, 12, 14, 20, 31))]

        saved: dict = {}
        tick = {"n": 0}

        def should_ckpt() -> bool:
            tick["n"] += 1
            return tick["n"] == 2  # fire a time-based checkpoint after the 2nd forward batch

        def ckpt(res) -> None:
            saved.update(res)

        plm.embed_sequences(
            useq, poolings=pools, max_tokens_per_batch=40, show_progress=False,
            should_checkpoint=should_ckpt, checkpoint_cb=ckpt,
        )
        self.assertGreater(len(saved), 0)
        self.assertLess(len(saved), len(useq))

        with tempfile.TemporaryDirectory() as tmp:
            pp = Path(tmp) / "chunk_0000.partial.parquet"
            save_partial_checkpoint(pp, saved, pools)
            loaded = load_partial_checkpoint(pp, pools)
        self.assertEqual(set(loaded), set(saved))

        StubPLM.calls = 0
        resumed = plm.embed_sequences(
            useq, poolings=pools, max_tokens_per_batch=40, show_progress=False, precomputed=loaded,
        )
        calls_resumed = StubPLM.calls
        StubPLM.calls = 0
        fresh = plm.embed_sequences(useq, poolings=pools, max_tokens_per_batch=40, show_progress=False)
        self.assertLess(calls_resumed, StubPLM.calls)
        for p in pools:
            np.testing.assert_allclose(resumed[p], fresh[p], rtol=1e-6)

    def test_partition_by_max_len_weight_and_cpu_partition_guard(self) -> None:
        # Exact weight = n_proteins * len_of_longest_protein <= 1200
        # [300, 400] -> 2 * 400 = 800 <= 1200
        # adding 500 -> 3 * 500 = 1500 > 1200 -> starts new chunk [500, 600] (2 * 600 = 1200)
        # adding 1800 -> single item > 1200 allowed as 1-item chunk [1800]
        seqs = ["A" * 300, "C" * 400, "G" * 500, "T" * 600, "W" * 1800]
        chunks = partition_by_max_len_weight(seqs, max_weight=1200)
        self.assertEqual([len(c) for c in chunks], [2, 2, 1])
        self.assertLessEqual(len(chunks[0]) * max(len(s) for s in chunks[0]), 1200)
        self.assertLessEqual(len(chunks[1]) * max(len(s) for s in chunks[1]), 1200)

        # Max items cap (`every few thousand proteins`) also splits chunks cleanly
        short_seqs = ["A" * 50] * 7
        capped = partition_by_max_len_weight(short_seqs, max_weight=100_000, max_items_per_chunk=3)
        self.assertEqual([len(c) for c in capped], [3, 3, 1])

        # CPU-only partition guard rejects GPU, FPGA, and 3TB partitions
        for ok_part in ("amd-512", "amd-3tb", "intel-256", "intel-512", "intel-128"):
            _validate_cpu_only_partition(ok_part)
        for bad_part in ("gpu-8-v100", "gpu-4-a100", "gpu-8-h100", "gpu-4-h200", "fpga-3-u50"):
            with self.assertRaises(ValueError):
                _validate_cpu_only_partition(bad_part)


class TestPLMCPUModelsIntegration(unittest.TestCase):
    """
    End-to-end CPU model tests (run when `data/plm_models/{esm2_150,ankh2_large}` and
    `data/pddb2/` exist on disk).
    """

    def test_esm2_150_pddb2_numerical_parity_and_schema(self) -> None:
        pddb2_dir = PROJECT_ROOT / "data" / "pddb2"
        fasta_gz = pddb2_dir / "uniprot_sprot.fasta.gz"
        esm_dir = DEFAULT_MODELS_DIR / "esm2_150"
        if not (_is_local_model_complete(esm_dir) and fasta_gz.exists()):
            self.skipTest("esm2_150 model or data/pddb2/uniprot_sprot.fasta.gz not available locally.")

        # Confirm pure CPU execution
        self.assertFalse(torch.cuda.is_available(), "pprism_cpu environment must be CPU-only.")

        # Pick real Swiss-Prot proteins present in data/pddb2/esm2_150.*.parquet,
        # including short/medium proteins AND >1800-aa BRCA1 (P38398, 1863 aa) to test N+C cutting!
        candidate_ids = ["P01308", "P69905", "P04637", "P38398"]
        ref_ids_df = (
            pl.scan_parquet(pddb2_dir / "esm2_150.mean.parquet")
            .filter(pl.col("id").is_in(candidate_ids))
            .select("id")
            .collect()
        )
        test_ids = ref_ids_df["id"].to_list()
        self.assertGreaterEqual(len(test_ids), 3, f"Expected Swiss-Prot test IDs in pddb2, got {test_ids}")
        self.assertIn("P38398", test_ids, "Expected >1800-aa P38398 (BRCA1) in data/pddb2 reference.")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "esm2_out"
            written = extract_fasta_to_pddb2_parquets(
                fasta_path=fasta_gz,
                output_dir=out_dir,
                model_name_or_tag="esm2_150",
                poolings=DEFAULT_POOLINGS,
                protein_ids=test_ids,
                models_dir=DEFAULT_MODELS_DIR,
                local_files_only=True,
                show_progress=False,
            )

            for pooling in DEFAULT_POOLINGS:
                pq_path = written[pooling]
                self.assertTrue(pq_path.is_file())
                df_new = pl.read_parquet(pq_path).sort("id")
                self.assertEqual(
                    df_new.schema,
                    {"id": pl.String, pooling: pl.Array(pl.Float32, 640)},
                )

                df_ref = (
                    pl.scan_parquet(pddb2_dir / f"esm2_150.{pooling}.parquet")
                    .filter(pl.col("id").is_in(df_new["id"].to_list()))
                    .collect()
                    .sort("id")
                )
                self.assertEqual(df_new["id"].to_list(), df_ref["id"].to_list())

                mat_new = df_new[pooling].to_numpy().astype(np.float64)
                mat_ref = df_ref[pooling].to_numpy().astype(np.float64)

                # Cosine similarity per protein between GPU-FP16 PDDB 2 reference and CPU-FP32 extraction
                dots = np.sum(mat_new * mat_ref, axis=1)
                norms = np.linalg.norm(mat_new, axis=1) * np.linalg.norm(mat_ref, axis=1)
                cos_sims = dots / norms
                min_cos = float(np.min(cos_sims))
                max_abs = float(np.max(np.abs(mat_new - mat_ref)))
                print(
                    f"[parity esm2_150.{pooling:<5}] min_cos_sim={min_cos:.7f} | "
                    f"max_abs_diff={max_abs:.5f} (across {df_new['id'].to_list()})"
                )
                self.assertGreater(
                    min_cos,
                    0.9998,
                    f"Cosine similarity too low for esm2_150.{pooling}: {cos_sims}",
                )

            # Verify direct downstream compatibility with predict_onnx_metamodel loader
            loaded_ids, pool_map = _load_poolings_from_pddb2_dir(
                pddb2_dir=out_dir,
                plm_tag="esm2_150",
                required_poolings=["parti", "std", "max"],
            )
            self.assertEqual(loaded_ids, sorted(df_new["id"].to_list()))
            for col in ("parti", "std", "max"):
                self.assertEqual(pool_map[col].shape, (len(loaded_ids), 640))
                self.assertEqual(pool_map[col].dtype, np.float32)

            # Verify CLI entrypoint end-to-end on a 2-protein subset
            cli_out_dir = Path(tmp) / "cli_out"
            cli_main(
                [
                    "--fasta",
                    str(fasta_gz),
                    "--protein-ids",
                    test_ids[0],
                    test_ids[1],
                    "--models",
                    "esm2_150",
                    "--output-dir",
                    str(cli_out_dir),
                    "--local-files-only",
                    "--no-progress",
                ]
            )
            for pooling in DEFAULT_POOLINGS:
                self.assertTrue((cli_out_dir / f"esm2_150.{pooling}.parquet").is_file())

    def test_ankh2_large_cpu_extraction_and_schema(self) -> None:
        ankh_dir = DEFAULT_MODELS_DIR / "ankh2_large"
        if not _is_local_model_complete(ankh_dir):
            self.skipTest("ankh2_large model not available locally.")

        # Verify Ankh2 T5EncoderModel loads the trained shared token embedding matrix
        # (norm ~ 1467.03), NOT a randomly initialized fallback!
        ankh_plm = load_cpu_plm("ankh2_large", models_dir=DEFAULT_MODELS_DIR, local_files_only=True)
        shared_norm = float(ankh_plm.model.shared.weight.detach().norm().item())
        enc_emb_norm = float(ankh_plm.model.encoder.embed_tokens.weight.detach().norm().item())
        self.assertAlmostEqual(shared_norm, enc_emb_norm, places=4)
        self.assertGreater(
            shared_norm,
            1400.0,
            f"Ankh2 shared.weight norm {shared_norm:.2f} looks randomly initialized instead of trained (~1467.03)!",
        )
        del ankh_plm

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            user_fasta = tmp_path / "user_proteins.fasta"
            # Include 3 distinct proteins (including standard 20 aa + ambiguous 'X'/'U')
            user_fasta.write_text(
                ">sp|P01308|INS_HUMAN\n"
                "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAED"
                "LQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN\n"
                ">user_seleno_prot custom protein with U and X\n"
                "ACDEFGHIKLMNPQRSTVWYUXACDEFGHIKLMNPQRSTVWY\n"
                ">user_short_peptide\n"
                "MKTIIALSYIFCLVFADYKDDDDK\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "ankh2_out"
            comb_pq = tmp_path / "ankh2_combined.parquet"
            written = extract_fasta_to_pddb2_parquets(
                fasta_path=user_fasta,
                output_dir=out_dir,
                model_name_or_tag="ankh2_large",
                poolings=DEFAULT_POOLINGS,
                models_dir=DEFAULT_MODELS_DIR,
                local_files_only=True,
                combined_parquet=comb_pq,
                show_progress=False,
            )

            expected_ids = ["P01308", "user_seleno_prot", "user_short_peptide"]
            for pooling in DEFAULT_POOLINGS:
                pq_path = written[pooling]
                self.assertEqual(pq_path.name, f"ankh2_large.{pooling}.parquet")
                df = pl.read_parquet(pq_path)
                self.assertEqual(df["id"].to_list(), expected_ids)
                self.assertEqual(
                    df.schema,
                    {"id": pl.String, pooling: pl.Array(pl.Float32, 1536)},
                )
                mat = df[pooling].to_numpy()
                self.assertEqual(mat.shape, (3, 1536))
                self.assertTrue(np.isfinite(mat).all())
                self.assertGreater(float(np.linalg.norm(mat, axis=1).min()), 0.1)
                # Distinct proteins must produce distinct embeddings
                self.assertGreater(float(np.max(np.abs(mat[0] - mat[1]))), 1e-3)

            df_comb = pl.read_parquet(comb_pq)
            self.assertEqual(
                df_comb.columns,
                ["id", "mean", "parti", "std", "max"],
            )
            print(
                f"[ankh2_large CPU] Verified 3 proteins x 1536d across {list(DEFAULT_POOLINGS)} "
                f"(mean norm={float(np.linalg.norm(df_comb['parti'].to_numpy(), axis=1).mean()):.3f})"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
