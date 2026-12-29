"""
Unit, CLI, and numerical parity tests for `proteo_prism.context_autoencoders`
and `bin/encode_context_autoencoders_cpu.py`.

Verifies:
  1. `OneHotEncoder` fit/predict/save/load round-trip and raw 15-col InterProScan parsing.
  2. Loading `models/interpro_autoencoder` and `models/taxid_autoencoder` on CPU in `pprism_cpu`.
  3. Exact numerical parity (`max_abs_diff < 1e-5`) of `encode_interpro_table` and
     `encode_taxid_table` against `data/pddb2/emb.interpro_autoencoded.parquet` and
     `data/pddb2/emb.taxid_autoencoded.parquet` (including zero-domain empty proteins,
     sparse InterProScan missing-ID auto-fill, and CLI invocation).
  4. Seamless downstream loading alongside PLM poolings via
     `predict_onnx_metamodel._load_poolings_from_pddb2_dir`.
"""
from __future__ import annotations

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

from encode_context_autoencoders_cpu import main as cli_main
from predict_onnx_metamodel import _load_poolings_from_pddb2_dir
from proteo_prism.context_autoencoders import (
    DEFAULT_INTERPRO_MODEL_DIR,
    DEFAULT_TAXID_MODEL_DIR,
    AutoEncoderWrapper,
    OneHotEncoder,
    encode_interpro_table,
    encode_taxid_table,
    parse_interpro_raw,
    parsed_interpro_to_data,
)


class TestContextAutoencodersUnit(unittest.TestCase):
    def test_onehot_encoder_and_raw_interproscan_parser(self) -> None:
        fams = [["IPR0001", "IPR0002"], ["IPR0002", "IPR0003"], []]
        ohe = OneHotEncoder(max_families=2).fit(fams)
        mat = ohe.predict(fams)
        self.assertEqual(mat.shape, (3, 2))
        self.assertEqual(float(mat[2].sum()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ohe.save(tmp_p / "ohe_model")
            ohe2 = OneHotEncoder.load(tmp_p / "ohe_model")
            np.testing.assert_array_equal(mat, ohe2.predict(fams))

            # Raw 15-column InterProScan TSV (including '-' non-InterPro rows)
            raw_ipr = tmp_p / "interproscan_raw.tsv"
            raw_ipr.write_text(
                "\t".join(
                    [
                        "B8IYH3", "md5", "300", "Pfam", "PF0001", "desc", "1", "100",
                        "1e-20", "T", "28-12-2026", "IPR013005", "Domain A", "-", "-",
                    ]
                )
                + "\n"
                + "\t".join(
                    [
                        "B8IYH3", "md5", "300", "Gene3D", "G3D", "desc", "5", "120",
                        "1e-15", "T", "28-12-2026", "IPR002136", "Domain B", "-", "-",
                    ]
                )
                + "\n"
                + "\t".join(
                    [
                        "B8IYH3", "md5", "300", "MobiDBLite", "mobidb", "disorder", "1", "30",
                        "-", "T", "28-12-2026", "-", "-", "-", "-",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            parsed_tsv = tmp_p / "parsed.tsv"
            mapping = parse_interpro_raw(raw_ipr, parsed_tsv)
            self.assertEqual(mapping, {"B8IYH3": ["IPR002136", "IPR013005"]})
            ids_arr, clean = parsed_interpro_to_data(parsed_tsv)
            self.assertEqual(list(ids_arr), ["B8IYH3"])
            self.assertEqual(clean, [["IPR002136", "IPR013005"]])

    def test_autoencoder_wrapper_synthetic_save_load_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "tiny_ae"
            vocab = [f"T{i}" for i in range(16)]
            ae = AutoEncoderWrapper(
                input_dim=16,
                embedding_dim=4,
                predefined_vocab=vocab,
                intermediary_len=8,
                device="cpu",
                n_threads=1,
                verbose=False,
            )
            ae.actual_input_dim = 16
            from proteo_prism.context_autoencoders import InterProAutoencoder

            torch.manual_seed(7)
            ae.model = InterProAutoencoder(16, 4, intermediary_len=8)
            ae.save(mdir)
            # Simulate distributed checkpoint without history.json
            (mdir / "history.json").unlink()

            loaded = AutoEncoderWrapper.load(mdir, device="cpu", n_threads=1, verbose=False)
            self.assertEqual(loaded.intermediary_len, 8)
            samples = [["T0", "T3"], [], ["T15", "UNKNOWN_TERM"]]
            np.testing.assert_allclose(
                ae.predict(samples),
                loaded.predict(samples),
                rtol=1e-6,
                atol=1e-6,
            )
            self.assertEqual(loaded.predict([]).shape, (0, 4))


class TestContextAutoencodersPDDBParity(unittest.TestCase):
    def test_interpro_and_taxid_exact_pddb2_parity_and_cli(self) -> None:
        pddb2_dir = PROJECT_ROOT / "data" / "pddb2"
        ipr_tsv = pddb2_dir / "interpro.tsv"
        tax_tsv = pddb2_dir / "taxid.tsv"
        ref_ipr_pq = pddb2_dir / "emb.interpro_autoencoded.parquet"
        ref_tax_pq = pddb2_dir / "emb.taxid_autoencoded.parquet"

        if not (
            (DEFAULT_INTERPRO_MODEL_DIR / "model.pth").is_file()
            and (DEFAULT_TAXID_MODEL_DIR / "model.pth").is_file()
            and ipr_tsv.is_file()
            and tax_tsv.is_file()
            and ref_ipr_pq.is_file()
            and ref_tax_pq.is_file()
        ):
            self.skipTest("Autoencoder models or data/pddb2 TSV/Parquet references not present.")

        # Pick first-occurrence (uncorrupted by PDDB's `len(non_redundant)-1` indexing bug)
        # rows from interpro.tsv and taxid.tsv, plus duplicate rows ('A2BR66', 'B4Q572')
        def _first_occurrence_ids(tsv_path: Path, id_col: str, terms_col: str, limit: int) -> set[str]:
            df_t = pl.read_csv(
                tsv_path, separator="\t", infer_schema_length=0, null_values=[], quote_char=None
            )
            seen_terms: set[str] = set()
            first_ids: set[str] = set()
            for pid, raw_t in zip(df_t[id_col].to_list(), df_t[terms_col].to_list()):
                norm_t = ";".join(x.strip() for x in (raw_t or "").split(";"))
                if norm_t not in seen_terms:
                    seen_terms.add(norm_t)
                    first_ids.add(pid)
                    if len(first_ids) >= limit:
                        break
            return first_ids

        ipr_first_ids = _first_occurrence_ids(ipr_tsv, "ids", "terms", 120)
        tax_first_ids = _first_occurrence_ids(tax_tsv, "uniprot_id", "lineage", 120)
        seed_ids = ["Q97E66", "A2BR66", "B8IYH3", "B4Q572", "P0DPR3", "P83570", "P62968", "P62969"]
        subset_ids = list(dict.fromkeys([*seed_ids, *sorted(ipr_first_ids)[:80], *sorted(tax_first_ids)[:80]]))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "recalc_ctx"
            cli_main(
                [
                    "--interpro-input",
                    str(ipr_tsv),
                    "--taxid-input",
                    str(tax_tsv),
                    "--output-dir",
                    str(out_dir),
                    "--protein-ids",
                    *subset_ids,
                    "--device",
                    "cpu",
                    "--n-threads",
                    "4",
                ]
            )

            ipr_out = out_dir / "emb.interpro_autoencoded.parquet"
            tax_out = out_dir / "emb.taxid_autoencoded.parquet"
            self.assertTrue(ipr_out.is_file())
            self.assertTrue(tax_out.is_file())

            # 1. Verify InterPro schema, duplicate consistency, and exact parity on uncorrupted first-occurrence rows
            df_ipr_new = pl.read_parquet(ipr_out).sort("id")
            self.assertEqual(
                df_ipr_new.schema,
                {"id": pl.String, "emb": pl.Array(pl.Float64, 32), "interpros": pl.String},
            )
            # Both Q97E66 and B4Q572 have empty '' InterPro annotations -> must get identical embeddings
            q97_vec = df_ipr_new.filter(pl.col("id") == "Q97E66")["emb"].to_numpy()[0]
            b4q_vec = df_ipr_new.filter(pl.col("id") == "B4Q572")["emb"].to_numpy()[0]
            np.testing.assert_allclose(q97_vec, b4q_vec, atol=1e-7)

            df_ipr_first_new = df_ipr_new.filter(pl.col("id").is_in(ipr_first_ids)).sort("id")
            df_ipr_ref = (
                pl.scan_parquet(ref_ipr_pq)
                .filter(pl.col("id").is_in(df_ipr_first_new["id"].to_list()))
                .collect()
                .sort("id")
            )
            self.assertEqual(df_ipr_first_new["id"].to_list(), df_ipr_ref["id"].to_list())
            ipr_max_abs = float(
                np.max(np.abs(df_ipr_first_new["emb"].to_numpy() - df_ipr_ref["emb"].to_numpy()))
            )
            print(
                f"[parity interpro_autoencoder] first_occ_n={df_ipr_first_new.height} | max_abs_diff={ipr_max_abs:.2e}"
            )
            self.assertLess(ipr_max_abs, 1e-5)

            # 2. Verify TaxID schema and exact parity on uncorrupted first-occurrence rows
            df_tax_new = pl.read_parquet(tax_out).sort("id")
            self.assertEqual(
                df_tax_new.schema,
                {"id": pl.String, "emb": pl.Array(pl.Float64, 32), "taxids": pl.String},
            )
            df_tax_first_new = df_tax_new.filter(pl.col("id").is_in(tax_first_ids)).sort("id")
            df_tax_ref = (
                pl.scan_parquet(ref_tax_pq)
                .filter(pl.col("id").is_in(df_tax_first_new["id"].to_list()))
                .collect()
                .sort("id")
            )
            self.assertEqual(df_tax_first_new["id"].to_list(), df_tax_ref["id"].to_list())
            tax_max_abs = float(
                np.max(np.abs(df_tax_first_new["emb"].to_numpy() - df_tax_ref["emb"].to_numpy()))
            )
            print(
                f"[parity taxid_autoencoder   ] first_occ_n={df_tax_first_new.height} | max_abs_diff={tax_max_abs:.2e}"
            )
            self.assertLess(tax_max_abs, 1e-5)
            df_ipr_ref_q97 = (
                pl.scan_parquet(ref_ipr_pq).filter(pl.col("id") == "Q97E66").collect()
            )

            # 3. Verify sparse raw InterProScan missing-ID auto-fill matches empty-InterPro baseline
            sparse_raw = Path(tmp) / "sparse_raw.tsv"
            sparse_raw.write_text(
                "\t".join(
                    [
                        "B8IYH3", "md5", "300", "Pfam", "PF1", "d", "1", "50",
                        "1e-9", "T", "28-12-2026", "IPR002136", "d", "-", "-",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            sparse_out = Path(tmp) / "sparse_ipr.parquet"
            encode_interpro_table(
                input_path=sparse_raw,
                output_parquet=sparse_out,
                protein_ids=["B8IYH3", "Q97E66"],
                fill_missing_ids_with_empty=True,
                raw_interproscan=True,
                device="cpu",
                n_threads=2,
                verbose=False,
            )
            df_sp = pl.read_parquet(sparse_out).sort("id")
            self.assertEqual(df_sp["id"].to_list(), ["B8IYH3", "Q97E66"])
            q97_new = df_sp.filter(pl.col("id") == "Q97E66")["emb"].to_numpy()[0]
            q97_ref = df_ipr_ref_q97["emb"].to_numpy()[0]
            np.testing.assert_allclose(q97_new, q97_ref, atol=1e-6)

            # 4. Verify seamless joint loading with PLM poolings in predict_onnx_metamodel
            recalc_dir = PROJECT_ROOT / "data" / "pddb2_recalc"
            if (recalc_dir / "esm2_150.parti.parquet").is_file():
                for pool_col in ("parti", "std", "max"):
                    (
                        pl.scan_parquet(recalc_dir / f"esm2_150.{pool_col}.parquet")
                        .filter(pl.col("id").is_in(subset_ids))
                        .collect()
                        .write_parquet(out_dir / f"esm2_150.{pool_col}.parquet")
                    )
                loaded_ids, pool_map = _load_poolings_from_pddb2_dir(
                    pddb2_dir=out_dir,
                    plm_tag="esm2_150",
                    required_poolings=["parti", "std", "max", "interpro", "taxid"],
                )
                self.assertGreater(len(loaded_ids), 0)
                self.assertEqual(pool_map["parti"].shape, (len(loaded_ids), 640))
                self.assertEqual(pool_map["interpro"].shape, (len(loaded_ids), 32))
                self.assertEqual(pool_map["taxid"].shape, (len(loaded_ids), 32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
