"""
FuncA: Bounded Freq x IA GO term clustering for Proteo-Prism, including per-cluster
percentages of 100%-NaN rows in Y across all 6 protein split partitions
(split_0 .. split_{K-1} and test).

Usage example:
    env/bin/python bin/cluster_go_terms.py --min-proteins 40 --min-cluster-size 24 --max-cluster-size 32
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from compute_ia import compute_go_ia
from proteo_prism.clustering import GOCluster, build_ontology_clusters
from proteo_prism.gene_ontology import (
    STRICT_BACKBONE_RELATIONS,
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.go_data import (
    DEFAULT_EVIDENCE_COLS,
    ONTOLOGY_CONFIG,
    VALID_EVIDENCE_COLS,
    OntologyTermData,
    load_clean_go_graph,
    load_ia_dict,
    prepare_ontology_terms,
)
from proteo_prism.manipulate_y import find_conditional_zeros
from proteo_prism.plotting import (
    plot_all_nan_profile,
    plot_combined_overview,
    plot_ontology_clustering,
)


def _find_default_split_parquet(splits_root: Path) -> Path | None:
    if not splits_root.exists():
        return None
    preferred = sorted(splits_root.glob("protein_split-test_perc=0.10-*/protein_splits.parquet"))
    if preferred:
        return preferred[-1]
    any_split = sorted(splits_root.glob("protein_split-*/protein_splits.parquet"))
    return any_split[-1] if any_split else None


def _compute_cluster_all_nan_percentages(
    ont: str,
    clusters: list[GOCluster],
    pddb2_dir: Path,
    splits_df: pl.DataFrame,
    parents_dict_full: dict[str, set[str]],
    children_dict_full: dict[str, set[str]],
    children_dict_direct: dict[str, set[str]],
) -> dict:
    """
    Compute for every cluster in `clusters` the exact percentage of rows in each of the
    6 split partitions (`split_0` .. `split_{K-1}` and `test`) where ALL target columns
    in `Y` are `NaN`:
      - `all_nan_y_pct`: considering all 7 valid evidence columns (`exp, phylo, curated,
        exp_not, phylo_not, curated_not, derived_not`) with True-Path propagation
        (rows having only negative annotations are non-NaN and counted as informative!).
      - `all_nan_y_with_cond_pct`: additionally considering `conditional_not` (direct
        unannotated children of confirmed positive parents).
    """
    partition_order = sorted(
        [lbl for lbl in splits_df["split_label"].unique().to_list() if lbl.startswith("split_")],
        key=lambda s: int(s.split("_")[-1]),
    ) + ["test"]

    part_totals: dict[str, int] = {
        p: int((splits_df["split_label"] == p).sum()) for p in partition_order
    }
    id_to_part_and_idx: dict[str, tuple[str, int]] = {}
    for row_idx, (pid, s_lbl) in enumerate(splits_df.select(["id", "split_label"]).iter_rows()):
        id_to_part_and_idx[pid] = (s_lbl, row_idx)

    universe_terms = {t for c in clusters for t in c.terms}
    parquet_path = pddb2_dir / ONTOLOGY_CONFIG[ont]["parquet"]
    ann_df = (
        pl.scan_parquet(parquet_path)
        .select(["id", *VALID_EVIDENCE_COLS])
        .filter(
            pl.col("id").is_in(list(id_to_part_and_idx.keys()))
            & pl.any_horizontal([pl.col(col).list.len() > 0 for col in VALID_EVIDENCE_COLS])
        )
        .collect()
    )

    # Index: term -> partition -> set of integer protein indices with non-NaN evidence
    term_part_owa: dict[str, dict[str, set[int]]] = {
        t: defaultdict(set) for t in universe_terms
    }
    term_part_soft: dict[str, dict[str, set[int]]] = {
        t: defaultdict(set) for t in universe_terms
    }

    pos_cols = ["exp", "phylo", "curated"]
    neg_cols = ["exp_not", "phylo_not", "curated_not", "derived_not"]

    for row in ann_df.iter_rows(named=True):
        part_info = id_to_part_and_idx.get(row["id"])
        if part_info is None:
            continue
        p_lbl, p_idx = part_info

        confirmed: set[str] = set()
        for col in pos_cols:
            items = row[col]
            if items:
                confirmed.update(items)
                for g in items:
                    anc = parents_dict_full.get(g)
                    if anc:
                        confirmed.update(anc)

        explicit_nots: set[str] = set()
        for col in neg_cols:
            items = row[col]
            if items:
                explicit_nots.update(items)
                for g in items:
                    desc = children_dict_full.get(g)
                    if desc:
                        explicit_nots.update(desc)
        explicit_nots -= confirmed

        owa_terms = (confirmed | explicit_nots) & universe_terms
        for t in owa_terms:
            term_part_owa[t][p_lbl].add(p_idx)
            term_part_soft[t][p_lbl].add(p_idx)

        cond_nots = find_conditional_zeros(confirmed, explicit_nots, children_dict_direct) & universe_terms
        for t in cond_nots:
            term_part_soft[t][p_lbl].add(p_idx)

    for c in clusters:
        owa_pct_by_part: dict[str, float] = {}
        soft_pct_by_part: dict[str, float] = {}
        for p_lbl in partition_order:
            total_p = part_totals[p_lbl]
            if total_p == 0:
                owa_pct_by_part[p_lbl] = 0.0
                soft_pct_by_part[p_lbl] = 0.0
                continue
            informative_owa: set[int] = set()
            informative_soft: set[int] = set()
            for t in c.terms:
                informative_owa.update(term_part_owa[t][p_lbl])
                informative_soft.update(term_part_soft[t][p_lbl])

            owa_pct_by_part[p_lbl] = 100.0 * (total_p - len(informative_owa)) / total_p
            soft_pct_by_part[p_lbl] = 100.0 * (total_p - len(informative_soft)) / total_p

        c.all_nan_y_pct = owa_pct_by_part
        c.all_nan_y_with_cond_pct = soft_pct_by_part

    # Ontology-level summary of all-NaN row percentages across clusters
    summary_by_part: dict[str, dict[str, float]] = {}
    for p_lbl in partition_order:
        vals_owa = np.array([c.all_nan_y_pct[p_lbl] for c in clusters], dtype=float)
        vals_soft = np.array([c.all_nan_y_with_cond_pct[p_lbl] for c in clusters], dtype=float)
        summary_by_part[p_lbl] = {
            "n_partition_proteins": part_totals[p_lbl],
            "owa_all_nan_pct_min": round(float(np.min(vals_owa)), 2),
            "owa_all_nan_pct_mean": round(float(np.mean(vals_owa)), 2),
            "owa_all_nan_pct_median": round(float(np.median(vals_owa)), 2),
            "owa_all_nan_pct_max": round(float(np.max(vals_owa)), 2),
            "soft_with_cond_all_nan_pct_mean": round(float(np.mean(vals_soft)), 2),
        }
    return summary_by_part


def run_clustering(
    min_proteins: int,
    min_cluster_size: int,
    max_cluster_size: int,
    ontologies: list[str],
    evidence_cols: list[str],
    data_dir: Path,
    split_parquet: Path | None = None,
    ia_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    if min_cluster_size < 1 or max_cluster_size < min_cluster_size:
        raise ValueError(
            f"Expected 1 <= min_cluster_size <= max_cluster_size, got [{min_cluster_size}, {max_cluster_size}]"
        )

    obo_path = data_dir / "go-basic.obo"
    pddb2_dir = data_dir / "pddb2"
    resolved_ia_path = ia_path or (data_dir / "go_ia.tsv")

    if not obo_path.exists():
        raise FileNotFoundError(f"Missing GO OBO file at {obo_path}. Run bin/download_data.py first.")
    if not resolved_ia_path.exists():
        print(f"IA file not found at {resolved_ia_path}; computing it now...")
        compute_go_ia(data_dir=data_dir, evidence_cols=evidence_cols, output_path=resolved_ia_path)

    resolved_split_parquet = split_parquet or _find_default_split_parquet(PROJECT_ROOT / "outputs" / "splits")
    splits_df: pl.DataFrame | None = None
    parents_dict_full = children_dict_full = children_dict_direct = None
    if resolved_split_parquet is not None and resolved_split_parquet.exists():
        print(f"Loading protein split from {resolved_split_parquet} for 6-partition all-NaN Y metrics ...")
        splits_df = pl.read_parquet(resolved_split_parquet, columns=["id", "split_label"])
        # Target expansion must only use is_a / part_of (other relations are post-processing only)
        _, children_dict_direct = create_ontology_dictionaries(
            str(obo_path), relations=STRICT_BACKBONE_RELATIONS
        )
        parents_dict_full, children_dict_full, _ = create_ontology_dictionaries_full(
            str(obo_path), relations=STRICT_BACKBONE_RELATIONS
        )

    out_dir = output_dir or (
        PROJECT_ROOT / "outputs" / "go_clusterings" / f"clustering-{min_proteins}-{min_cluster_size}-{max_cluster_size}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading GO graph from {obo_path} ...")
    go_graph = load_clean_go_graph(obo_path)
    print(f"Loading Information Accretion from {resolved_ia_path} ...")
    ia_dict = load_ia_dict(resolved_ia_path)

    ontologies_payload: dict[str, dict] = {}
    term_rows: list[dict] = []
    protein_rows: list[dict] = []
    plot_items: list[tuple[OntologyTermData, list[GOCluster]]] = []
    clusters_by_ont: dict[str, list[GOCluster]] = {}

    for ont in ontologies:
        print(f"\n=== Processing {ONTOLOGY_CONFIG[ont]['label']} ===")
        ont_data = prepare_ontology_terms(
            ont=ont,
            go_graph=go_graph,
            ia_dict=ia_dict,
            pddb2_dir=pddb2_dir,
            min_proteins=min_proteins,
            evidence_cols=evidence_cols,
        )
        print(
            f"  Present terms: {ont_data.total_present_terms:,} | "
            f"Removed (< {min_proteins} prots): {ont_data.removed_low_freq:,} | "
            f"Removed (IA == 0): {ont_data.removed_zero_ia:,} | "
            f"Eligible terms: {len(ont_data.eligible_terms):,} | "
            f"Eligible proteins: {len(ont_data.eligible_proteins):,}"
        )

        clusters, term_to_cluster = build_ontology_clusters(
            ontology=ont,
            eligible_terms=ont_data.eligible_terms,
            term_freqs=ont_data.term_freqs,
            term_ias=ont_data.term_ias,
            protein_to_terms=ont_data.protein_to_terms,
            min_cluster_size=min_cluster_size,
            max_cluster_size=max_cluster_size,
        )

        sizes = [c.n_terms for c in clusters]
        print(
            f"  Generated {len(clusters)} clusters | "
            f"Cluster sizes: min={min(sizes) if sizes else 0}, "
            f"median={float(np.median(sizes)) if sizes else 0:.1f}, "
            f"max={max(sizes) if sizes else 0}"
        )

        all_nan_summary = None
        if (
            splits_df is not None
            and parents_dict_full is not None
            and children_dict_full is not None
            and children_dict_direct is not None
        ):
            print(f"  Computing 6-partition all-NaN Y percentages across {len(clusters)} clusters ...")
            all_nan_summary = _compute_cluster_all_nan_percentages(
                ont=ont,
                clusters=clusters,
                pddb2_dir=pddb2_dir,
                splits_df=splits_df,
                parents_dict_full=parents_dict_full,
                children_dict_full=children_dict_full,
                children_dict_direct=children_dict_direct,
            )
            s0 = all_nan_summary.get("split_0", {})
            te = all_nan_summary.get("test", {})
            print(
                f"  All-NaN Y_owa % across clusters -> "
                f"split_0 mean={s0.get('owa_all_nan_pct_mean')}% "
                f"[min={s0.get('owa_all_nan_pct_min')}%, max={s0.get('owa_all_nan_pct_max')}%] | "
                f"test mean={te.get('owa_all_nan_pct_mean')}% | "
                f"Y_soft(+cond_not) split_0 mean={s0.get('soft_with_cond_all_nan_pct_mean')}%"
            )

        clusters_by_ont[ont] = clusters
        all_ias = np.array([ont_data.term_ias[t] for t in ont_data.eligible_terms], dtype=float)
        all_freqs = np.array([ont_data.term_freqs[t] for t in ont_data.eligible_terms], dtype=int)

        ont_dict = {
            "label": ONTOLOGY_CONFIG[ont]["label"],
            "n_present_terms": ont_data.total_present_terms,
            "removed_low_freq": ont_data.removed_low_freq,
            "removed_zero_ia": ont_data.removed_zero_ia,
            "n_eligible_terms": len(ont_data.eligible_terms),
            "n_eligible_proteins": len(ont_data.eligible_proteins),
            "n_clusters": len(clusters),
            "cluster_size_min": int(min(sizes)) if sizes else 0,
            "cluster_size_max": int(max(sizes)) if sizes else 0,
            "ia_summary": {
                "min": round(float(np.min(all_ias)), 6) if len(all_ias) else 0.0,
                "mean": round(float(np.mean(all_ias)), 6) if len(all_ias) else 0.0,
                "max": round(float(np.max(all_ias)), 6) if len(all_ias) else 0.0,
            },
            "freq_summary": {
                "min": int(np.min(all_freqs)) if len(all_freqs) else 0,
                "mean": round(float(np.mean(all_freqs)), 2) if len(all_freqs) else 0.0,
                "max": int(np.max(all_freqs)) if len(all_freqs) else 0,
            },
        }
        if all_nan_summary is not None:
            ont_dict["all_nan_y_summary_by_partition"] = all_nan_summary
        ont_dict["clusters"] = [c.to_dict() for c in clusters]
        ontologies_payload[ont] = ont_dict

        for t in ont_data.eligible_terms:
            term_rows.append(
                {
                    "ontology": ont,
                    "cluster_id": term_to_cluster[t],
                    "term": t,
                    "name": ont_data.term_names[t],
                    "frequency": ont_data.term_freqs[t],
                    "ia": ont_data.term_ias[t],
                }
            )

        for prot_id in ont_data.eligible_proteins:
            protein_rows.append({"ontology": ont, "protein_id": prot_id})

        ont_plot_path = out_dir / f"clustering_{ont}.png"
        plot_ontology_clustering(
            ont_data=ont_data,
            clusters=clusters,
            min_proteins=min_proteins,
            min_c_size=min_cluster_size,
            max_c_size=max_cluster_size,
            out_path=ont_plot_path,
        )
        print(f"  Saved plot -> {ont_plot_path}")
        plot_items.append((ont_data, clusters))

    overview_plot_path = out_dir / "clustering_overview.png"
    plot_combined_overview(
        results_by_ont=plot_items,
        min_proteins=min_proteins,
        min_c_size=min_cluster_size,
        max_c_size=max_cluster_size,
        out_path=overview_plot_path,
    )
    print(f"\nSaved combined overview plot -> {overview_plot_path}")

    if splits_df is not None:
        nan_plot_path = out_dir / "all_nan_rows_profile.png"
        plot_all_nan_profile(
            clusters_by_ont=clusters_by_ont,
            min_c_size=min_cluster_size,
            max_c_size=max_cluster_size,
            out_path=nan_plot_path,
        )
        print(f"Saved all-NaN profile plot -> {nan_plot_path}")

    params_meta = {
        "min_proteins": min_proteins,
        "min_cluster_size": min_cluster_size,
        "max_cluster_size": max_cluster_size,
        "ontologies": ontologies,
        "evidence_cols": evidence_cols,
        "y_valid_evidence_cols_for_nan_check": VALID_EVIDENCE_COLS,
        "obo_file": str(obo_path.relative_to(PROJECT_ROOT)) if obo_path.is_relative_to(PROJECT_ROOT) else str(obo_path),
        "ia_file": str(resolved_ia_path.relative_to(PROJECT_ROOT))
        if resolved_ia_path.is_relative_to(PROJECT_ROOT)
        else str(resolved_ia_path),
    }
    if resolved_split_parquet is not None and resolved_split_parquet.exists():
        params_meta["split_file_for_nan_metrics"] = (
            str(resolved_split_parquet.relative_to(PROJECT_ROOT))
            if resolved_split_parquet.is_relative_to(PROJECT_ROOT)
            else str(resolved_split_parquet)
        )

    model_json = {
        "parameters": params_meta,
        "ontologies": ontologies_payload,
    }

    clusters_json_path = out_dir / "clusters.json"
    with open(clusters_json_path, "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2, ensure_ascii=False)
    print(f"Saved clustering JSON -> {clusters_json_path}")

    if term_rows:
        pl.DataFrame(term_rows).write_parquet(out_dir / "clustered_terms.parquet")
    if protein_rows:
        pl.DataFrame(protein_rows).write_parquet(out_dir / "eligible_proteins.parquet")

    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster eligible GO terms in (log10(Freq) x IA) space with bounded cluster sizes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-m",
        "--min-proteins",
        type=int,
        default=40,
        help="Minimum number of annotated Swiss-Prot proteins required per GO term",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=24,
        help="Minimum number of GO terms per cluster",
    )
    parser.add_argument(
        "--max-cluster-size",
        type=int,
        default=32,
        help="Maximum number of GO terms per cluster",
    )
    parser.add_argument(
        "--ontologies",
        nargs="+",
        choices=["mf", "bp", "cc"],
        default=["mf", "bp", "cc"],
        help="GO sub-ontologies to cluster separately",
    )
    parser.add_argument(
        "--evidence-cols",
        nargs="+",
        default=DEFAULT_EVIDENCE_COLS,
        help="Positive evidence columns from PDDB 2 GO parquets used for term frequency counting",
    )
    parser.add_argument(
        "--split-parquet",
        type=Path,
        default=None,
        help="Path to protein_splits.parquet used to compute per-cluster 6-partition all-NaN Y percentages",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Path to data directory containing go-basic.obo, go_ia.tsv, and pddb2/",
    )
    parser.add_argument(
        "--ia-path",
        type=Path,
        default=None,
        help="Explicit path to GO IA TSV (defaults to <data-dir>/go_ia.tsv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory (defaults to outputs/go_clusterings/clustering-{MIN_PROTEINS}-{MIN_C_SIZE}-{MAX_C_SIZE}/)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_clustering(
        min_proteins=args.min_proteins,
        min_cluster_size=args.min_cluster_size,
        max_cluster_size=args.max_cluster_size,
        ontologies=args.ontologies,
        evidence_cols=args.evidence_cols,
        data_dir=args.data_dir,
        split_parquet=args.split_parquet,
        ia_path=args.ia_path,
        output_dir=args.output_dir,
    )
