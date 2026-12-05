"""
CLI to materialize semi-ready feature Parquets (`test`, `fold_<k>_train`, `fold_<k>_val`
containing all poolings `mean`, `parti`, `std`, `max`) and 1-to-1 row-aligned target-matrix
Parquets for GO clusters (from `significant<k>.json` or all clusters) + DeepLoc.
"""
import argparse
import json
from pathlib import Path
import sys

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from proteo_prism.prepared_datasets import (
    ALL_POOLINGS,
    prepare_feature_parquets,
    prepare_target_parquets,
)
from select_significant_clusters import generate_significant_for_clustering_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build semi-ready fold/test feature and target-matrix Parquets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to ./data directory",
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "go_clusterings" / "clustering-40-64-128",
        help="GO clustering directory from FuncA",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "splits" / "protein_split-test_perc=0.10-splits=5-2026-12-03",
        help="Protein split directory from FuncB",
    )
    parser.add_argument(
        "--plm-tag",
        type=str,
        default="esm2_150",
        help="Embedding file prefix (`<plm_tag>.<pooling>.parquet` in data/pddb2/)",
    )
    parser.add_argument(
        "--significant-k",
        type=int,
        default=1,
        help="Prepare GO clusters listed in `<clustering_dir>/significant<k>.json` (ignored if --all-clusters)",
    )
    parser.add_argument(
        "--all-clusters",
        action="store_true",
        help="Prepare target matrices for ALL GO clusters in `clusters.json` instead of only `significant<k>`",
    )
    parser.add_argument(
        "--prepared-targets-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "prepared_targets",
        help="Root directory where prepared target-matrix Parquets are stored",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing semi-ready Parquets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_dir = prepare_feature_parquets(
        split_dir=args.split_dir,
        pddb2_dir=args.data_dir / "pddb2",
        plm_tag=args.plm_tag,
        poolings=ALL_POOLINGS,
        overwrite=args.overwrite,
    )

    cluster_ids_by_ont: dict[str, list[str]] | None = None
    if not args.all_clusters:
        sig_json_path, _ = generate_significant_for_clustering_dir(
            clustering_dir=args.clustering_dir,
            n_select=args.significant_k,
            overwrite=False,
        )
        sig_data = json.loads(sig_json_path.read_text(encoding="utf-8"))
        cluster_ids_by_ont = {
            ont: info["selected_cluster_ids"]
            for ont, info in sig_data["ontologies"].items()
        }

    prepare_target_parquets(
        split_dir=args.split_dir,
        features_dir=features_dir,
        clustering_dir=args.clustering_dir,
        data_dir=args.data_dir,
        prepared_targets_root=args.prepared_targets_root,
        cluster_ids_by_ont=cluster_ids_by_ont,
        include_deeploc=True,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

