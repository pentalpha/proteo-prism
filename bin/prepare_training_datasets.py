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

from proteo_prism.phase1_data import (
    load_best_extra_features,
    resolve_ref_config_path,
)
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
        default=PROJECT_ROOT / "outputs" / "go_clusterings" / "clustering-40-20-30",
        help="GO clustering directory from FuncA",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "splits" / "protein_split-test_perc=0.08-splits=5-2026-12-03",
        help="Protein split directory from FuncB",
    )
    parser.add_argument(
        "--plm-tag",
        type=str,
        default="esm2_150",
        help="Embedding file prefix (`<plm_tag>.<pooling>.parquet` in data/pddb2/)",
    )
    parser.add_argument(
        "--rep-perc",
        type=float,
        default=0.08,
        help="Percentage of representative clusters per ontology to prepare (default 0.08 = 8%%; ignored if --significant-k or --all-clusters)",
    )
    parser.add_argument(
        "--significant-k",
        type=int,
        default=None,
        help="Explicit fixed k representative clusters per ontology (overrides --rep-perc)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["MF", "BP", "CC", "DEEPLOC"],
        default=["MF", "BP", "CC", "DEEPLOC"],
        help="Tasks to prepare target matrices for",
    )
    parser.add_argument(
        "--all-clusters",
        action="store_true",
        help="Prepare target matrices for ALL GO clusters in `clusters.json` instead of only representative clusters",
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
    extra_by_task = load_best_extra_features(
        resolve_ref_config_path(args.data_dir, "best_extra_features.json")
    )
    extra_union = [f for t in args.tasks for f in extra_by_task.get(t.upper(), [])]
    poolings_to_prepare = list(dict.fromkeys([*ALL_POOLINGS, *extra_union]))
    features_dir = prepare_feature_parquets(
        split_dir=args.split_dir,
        pddb2_dir=args.data_dir / "pddb2",
        plm_tag=args.plm_tag,
        poolings=poolings_to_prepare,
        overwrite=args.overwrite,
    )

    go_onts = [t.lower() for t in args.tasks if t in ("MF", "BP", "CC")]
    include_deeploc = "DEEPLOC" in args.tasks

    cluster_ids_by_ont: dict[str, list[str]] | None = None
    if not args.all_clusters:
        if go_onts:
            sig_json_path, _ = generate_significant_for_clustering_dir(
                clustering_dir=args.clustering_dir,
                n_select=args.significant_k,
                rep_perc=None if args.significant_k is not None else args.rep_perc,
                ontologies=go_onts,
                overwrite=False,
            )
            sig_data = json.loads(sig_json_path.read_text(encoding="utf-8"))
            cluster_ids_by_ont = {
                ont: sig_data["ontologies"][ont]["selected_cluster_ids"]
                for ont in go_onts
                if ont in sig_data["ontologies"]
            }
        else:
            cluster_ids_by_ont = {}
    else:
        clusters_json = json.loads((args.clustering_dir / "clusters.json").read_text(encoding="utf-8"))
        cluster_ids_by_ont = {
            ont: [c["cluster_id"] for c in clusters_json["ontologies"][ont]["clusters"]]
            for ont in go_onts
            if ont in clusters_json["ontologies"]
        }

    # Explicitly exclude unselected GO ontologies so we only expand requested tasks
    for unused_ont in {"mf", "bp", "cc"} - set(go_onts):
        cluster_ids_by_ont[unused_ont] = []

    prepare_target_parquets(
        split_dir=args.split_dir,
        features_dir=features_dir,
        clustering_dir=args.clustering_dir,
        data_dir=args.data_dir,
        prepared_targets_root=args.prepared_targets_root,
        cluster_ids_by_ont=cluster_ids_by_ont,
        include_deeploc=include_deeploc,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()

