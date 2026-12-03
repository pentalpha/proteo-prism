"""
FuncA: Bounded Freq x IA GO term clustering for Proteo-Prism.

Usage example:
    env/bin/python bin/cluster_go_terms.py --min-proteins 50 --min-cluster-size 25 --max-cluster-size 60
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from compute_ia import compute_go_ia
from proteo_prism.clustering import GOCluster, build_ontology_clusters
from proteo_prism.go_data import (
    DEFAULT_EVIDENCE_COLS,
    ONTOLOGY_CONFIG,
    OntologyTermData,
    load_clean_go_graph,
    load_ia_dict,
    prepare_ontology_terms,
)
from proteo_prism.plotting import plot_combined_overview, plot_ontology_clustering


def run_clustering(
    min_proteins: int,
    min_cluster_size: int,
    max_cluster_size: int,
    ontologies: list[str],
    evidence_cols: list[str],
    data_dir: Path,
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

        all_ias = np.array([ont_data.term_ias[t] for t in ont_data.eligible_terms], dtype=float)
        all_freqs = np.array([ont_data.term_freqs[t] for t in ont_data.eligible_terms], dtype=int)

        ontologies_payload[ont] = {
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
            "clusters": [c.to_dict() for c in clusters],
        }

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

    model_json = {
        "parameters": {
            "min_proteins": min_proteins,
            "min_cluster_size": min_cluster_size,
            "max_cluster_size": max_cluster_size,
            "ontologies": ontologies,
            "evidence_cols": evidence_cols,
            "obo_file": str(obo_path.relative_to(PROJECT_ROOT)) if obo_path.is_relative_to(PROJECT_ROOT) else str(obo_path),
            "ia_file": str(resolved_ia_path.relative_to(PROJECT_ROOT))
            if resolved_ia_path.is_relative_to(PROJECT_ROOT)
            else str(resolved_ia_path),
        },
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
        default=64,
        help="Minimum number of GO terms per cluster",
    )
    parser.add_argument(
        "--max-cluster-size",
        type=int,
        default=128,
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
        help="Positive evidence columns from PDDB 2 GO parquets used for frequency counting",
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
        ia_path=args.ia_path,
        output_dir=args.output_dir,
    )

