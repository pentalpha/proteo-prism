"""
Standalone CPU inference CLI for converted Proteo-Prism ONNX cluster meta-models.

Requires ZERO GPU, `cupy`, `obonet`, or `networkx` packages — only `numpy`, `onnxruntime`,
and `polars` (or pure `.npy` inputs when `--input-npy` is used).

Usage examples:
    # 1. Run a single cluster meta-model on a semi-ready feature Parquet
    ./env/bin/python bin/predict_onnx_metamodel.py \
        --metamodel-dir outputs/experiments/<exp>/onnx_models/mf_c001 \
        --features-parquet outputs/splits/<split>/prepared_features/esm2_150/test.parquet \
        --output outputs/mf_c001_cpu_preds.parquet

    # 2. Run all clusters of a converted experiment directly from PDDB 2 pooling Parquets
    ./env/bin/python bin/predict_onnx_metamodel.py \
        --onnx-experiment-dir outputs/experiments/<exp>/onnx_models \
        --pddb2-dir data/pddb2 \
        --plm-tag esm2_150 \
        --output-dir outputs/cpu_predictions

    # 3. Run a single cluster meta-model on a raw float32 .npy matrix -> .npy scores
    ./env/bin/python bin/predict_onnx_metamodel.py \
        --metamodel-dir outputs/experiments/<exp>/onnx_models/mf_c001 \
        --input-npy my_features.npy \
        --output my_scores.npy
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.onnx_metamodel import (
    ONNXClusterMetaModel,
    ONNXExperimentMetaModels,
)


def _load_poolings_from_parquet(
    parquet_path: Path,
    required_poolings: list[str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    import polars as pl

    df = pl.read_parquet(parquet_path, columns=["id", *required_poolings])
    ids = df["id"].to_list()
    pool_map: dict[str, np.ndarray] = {}
    for col in required_poolings:
        s = df[col]
        if isinstance(s.dtype, pl.Array):
            pool_map[col] = s.to_numpy().astype(np.float32, copy=False)
        else:
            pool_map[col] = np.stack(s.to_list()).astype(np.float32, copy=False)
    return ids, pool_map


def _load_poolings_from_pddb2_dir(
    pddb2_dir: Path,
    plm_tag: str,
    required_poolings: list[str],
    protein_ids_file: Path | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    import polars as pl

    wanted_ids: list[str] | None = None
    if protein_ids_file is not None:
        wanted_ids = [
            ln.strip()
            for ln in protein_ids_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    aux_files = {
        "interpro": ("emb.interpro_autoencoded.parquet", "emb"),
        "taxid": ("emb.taxid_autoencoded.parquet", "emb"),
        "physic_core6_5bins": ("emb.physic_features.parquet", "physic_core6_5bins"),
        "physic_core8_4bins": ("emb.physic_features.parquet", "physic_core8_4bins"),
    }
    lf = None
    for col in required_poolings:
        if col in aux_files:
            fname, raw_col = aux_files[col]
            pq_path = pddb2_dir / fname
            if not pq_path.exists() and (pddb2_dir.parent / fname).exists():
                pq_path = pddb2_dir.parent / fname
        else:
            pq_path = pddb2_dir / f"{plm_tag}.{col}.parquet"
            raw_col = col
        if not pq_path.exists():
            raise FileNotFoundError(f"Missing pooling Parquet: {pq_path}")
        cur = pl.scan_parquet(pq_path).select(["id", pl.col(raw_col).alias(col)])
        if wanted_ids is not None:
            cur = cur.filter(pl.col("id").is_in(wanted_ids))
        lf = cur if lf is None else lf.join(cur, on="id", how="inner")

    assert lf is not None
    df = lf.drop_nulls(subset=required_poolings).collect().unique(subset=["id"], keep="first").sort("id")
    ids = df["id"].to_list()
    pool_map: dict[str, np.ndarray] = {}
    for col in required_poolings:
        s = df[col]
        if isinstance(s.dtype, pl.Array):
            pool_map[col] = s.to_numpy().astype(np.float32, copy=False)
        else:
            pool_map[col] = np.stack(s.to_list()).astype(np.float32, copy=False)
    return ids, pool_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run portable CPU inference with converted Proteo-Prism ONNX meta-models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    model_grp = parser.add_mutually_exclusive_group(required=True)
    model_grp.add_argument(
        "--metamodel-dir",
        type=Path,
        default=None,
        help="Path to a single converted cluster meta-model folder (`<onnx_models>/<cluster_id>`)",
    )
    model_grp.add_argument(
        "--onnx-experiment-dir",
        type=Path,
        default=None,
        help="Path to a converted experiment folder containing multiple cluster meta-models",
    )

    in_grp = parser.add_mutually_exclusive_group(required=True)
    in_grp.add_argument(
        "--features-parquet",
        type=Path,
        default=None,
        help="Path to a semi-ready feature Parquet containing `id` and pooling columns",
    )
    in_grp.add_argument(
        "--pddb2-dir",
        type=Path,
        default=None,
        help="Path to `data/pddb2` directory containing `<plm_tag>.<pooling>.parquet` files",
    )
    in_grp.add_argument(
        "--input-npy",
        type=Path,
        default=None,
        help="Path to a 2D float32 `.npy` feature matrix (single `--metamodel-dir` only)",
    )

    parser.add_argument(
        "--plm-tag",
        type=str,
        default="esm2_150",
        help="Embedding prefix when `--pddb2-dir` is used",
    )
    parser.add_argument(
        "--protein-ids-file",
        type=Path,
        default=None,
        help="Optional newline-separated UniProt ID filter when `--pddb2-dir` is used",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output `.parquet` or `.npy` file (used with `--metamodel-dir`)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for per-cluster `<cluster_id>_preds.parquet` files (used with `--onnx-experiment-dir`)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=None,
        help="Optional subset of tasks when `--onnx-experiment-dir` is used",
    )
    parser.add_argument(
        "--clusters",
        nargs="+",
        default=None,
        help="Optional subset of cluster IDs when `--onnx-experiment-dir` is used",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Row batch size for bounded-memory CPU inference",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help="Optional ONNX Runtime intra-op CPU thread count",
    )
    parser.add_argument(
        "--normalize-go",
        action="store_true",
        help="Apply embedded intra-cluster GO hierarchy normalization (`calc_normalized_y_pred`)",
    )
    parser.add_argument(
        "--include-splits",
        action="store_true",
        help="Include per-split columns (`split_0`, ...) alongside `ensemble_mean` in Parquet output",
    )
    parser.add_argument(
        "--wide-columns",
        action="store_true",
        help="Write one float32 column per target label instead of a fixed-size `Array(Float32, T)` column",
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="Verify SHA-256 checksums of all `.onnx` split files against `metadata.json` before loading",
    )
    return parser.parse_args()


def _write_cluster_parquet(
    out_path: Path,
    ids: list[str],
    target_labels: list[str],
    ens_pred: np.ndarray,
    split_preds: dict[str, np.ndarray] | None,
    wide_columns: bool,
) -> None:
    import polars as pl

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if wide_columns:
        cols_w: dict[str, object] = {"id": ids}
        for idx, lbl in enumerate(target_labels):
            cols_w[lbl] = ens_pred[:, idx]
        pl.DataFrame(cols_w).write_parquet(out_path)
        return

    arr_dtype = pl.Array(pl.Float32, len(target_labels))
    cols: dict[str, object] = {"id": ids}
    if split_preds:
        for sk in sorted(split_preds.keys(), key=lambda s: int(s.split("_")[-1])):
            cols[sk] = pl.Series(sk, split_preds[sk], dtype=arr_dtype)
    cols["ensemble_mean"] = pl.Series("ensemble_mean", ens_pred, dtype=arr_dtype)
    pl.DataFrame(cols).write_parquet(out_path)


def main() -> None:
    args = parse_args()

    if args.metamodel_dir is not None:
        if args.output is None:
            raise ValueError("`--output` is required when predicting with `--metamodel-dir`.")
        mm = ONNXClusterMetaModel.load(
            args.metamodel_dir,
            n_threads=args.n_threads,
            verify_checksums=args.verify_checksums,
        )

        if args.input_npy is not None:
            x_in = np.load(args.input_npy)
            preds = mm.predict(
                x_in,
                batch_size=args.batch_size,
                normalize_go=args.normalize_go,
                return_split_predictions=False,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.output, preds)
            print(f"Saved predictions {preds.shape} -> {args.output}")
            return

        if args.features_parquet is not None:
            ids, pool_map = _load_poolings_from_parquet(args.features_parquet, mm.poolings)
        else:
            plm_tag = mm.plm_tag or args.plm_tag
            ids, pool_map = _load_poolings_from_pddb2_dir(
                args.pddb2_dir, plm_tag, mm.poolings, args.protein_ids_file
            )

        if args.include_splits:
            ens_pred, split_preds = mm.predict(
                pool_map,
                batch_size=args.batch_size,
                normalize_go=args.normalize_go,
                return_split_predictions=True,
            )
        else:
            ens_pred = mm.predict(
                pool_map,
                batch_size=args.batch_size,
                normalize_go=args.normalize_go,
                return_split_predictions=False,
            )
            split_preds = None

        _write_cluster_parquet(
            out_path=args.output,
            ids=ids,
            target_labels=mm.target_labels,
            ens_pred=ens_pred,
            split_preds=split_preds,
            wide_columns=args.wide_columns,
        )
        print(
            f"Saved CPU meta-model predictions for '{mm.cluster_id}' "
            f"({len(ids):,} proteins x {mm.n_targets} targets, {mm.n_splits} ONNX splits) -> {args.output}"
        )
        return

    # Collection mode (`--onnx-experiment-dir`)
    if args.input_npy is not None:
        raise ValueError("`--input-npy` is only supported with `--metamodel-dir` (single cluster).")
    if args.output_dir is None:
        raise ValueError("`--output-dir` is required when predicting with `--onnx-experiment-dir`.")

    collection = ONNXExperimentMetaModels(
        args.onnx_experiment_dir,
        tasks=args.tasks,
        clusters=args.clusters,
        lazy=True,
        n_threads=args.n_threads,
    )
    req_poolings = collection.required_poolings
    if args.features_parquet is not None:
        ids, pool_map = _load_poolings_from_parquet(args.features_parquet, req_poolings)
    else:
        ids, pool_map = _load_poolings_from_pddb2_dir(
            args.pddb2_dir, args.plm_tag, req_poolings, args.protein_ids_file
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cid, mm in collection.models.items():
        if args.include_splits:
            ens_pred, split_preds = mm.predict(
                pool_map,
                batch_size=args.batch_size,
                normalize_go=args.normalize_go,
                return_split_predictions=True,
            )
        else:
            ens_pred = mm.predict(
                pool_map,
                batch_size=args.batch_size,
                normalize_go=args.normalize_go,
                return_split_predictions=False,
            )
            split_preds = None

        out_pq = args.output_dir / f"{cid}_preds.parquet"
        _write_cluster_parquet(
            out_path=out_pq,
            ids=ids,
            target_labels=mm.target_labels,
            ens_pred=ens_pred,
            split_preds=split_preds,
            wide_columns=args.wide_columns,
        )
        mm.unload_sessions()
        print(f"  [{cid}] saved {len(ids):,} x {mm.n_targets} -> {out_pq}")


if __name__ == "__main__":
    main()
