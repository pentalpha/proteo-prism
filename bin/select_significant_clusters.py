"""
CLI tool for Subtarefa: Clusters Significativos.

Operates on a specific GO clustering directory (from FuncA) and saves the selected
`k` representative clusters per ontology directly inside that clustering directory as:
  - `<clustering_dir>/significant<k>.json`
  - `<clustering_dir>/significant<k>.png`
"""
import argparse
import json
from pathlib import Path
import sys

BIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BIN_DIR.parent
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from proteo_prism.significant_clusters import (
    plot_significant_clusters,
    select_significant_clusters,
)


def generate_significant_for_clustering_dir(
    clustering_dir: Path,
    n_select: int = 1,
    ontologies: list[str] | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """
    Compute (or load if already present and not `overwrite`) `significant{n_select}.json`
    and `significant{n_select}.png` inside `clustering_dir`.
    """
    clusters_json_path = clustering_dir / "clusters.json"
    if not clusters_json_path.exists():
        raise FileNotFoundError(f"Missing clusters.json in {clustering_dir}")

    out_json = clustering_dir / f"significant{n_select}.json"
    out_plot = clustering_dir / f"significant{n_select}.png"
    if out_json.exists() and out_plot.exists() and not overwrite:
        print(f"[skip] {out_json} already exists")
        return out_json, out_plot

    clusters_json = json.loads(clusters_json_path.read_text(encoding="utf-8"))
    selections = select_significant_clusters(
        clusters_json=clusters_json,
        n_select=n_select,
        ontologies=ontologies,
    )

    # Include full cluster objects (with terms) for immediate downstream consumption
    payload = {
        "clustering_name": clustering_dir.name,
        "n_select": n_select,
        "ontologies": {
            ont: {
                **sel.to_dict(),
                "selected_clusters": sel.selected_clusters,
            }
            for ont, sel in selections.items()
        },
    }

    out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    plot_significant_clusters(clusters_json, selections, out_plot)

    for ont, sel in selections.items():
        print(f"[{ont.upper()}] Selected {sel.n_selected}/{sel.n_total_clusters} clusters:")
        for c in sel.selected_clusters:
            print(
                f"  - {c['cluster_id']}: {c['n_terms']} terms, "
                f"{c.get('n_proteins', 'N/A')} prots, "
                f"ia_mean={c['ia_mean']:.4f}, freq_mean={c['freq_mean']:.1f}"
            )
    print(f"Saved -> {out_json}")
    print(f"Saved -> {out_plot}")
    return out_json, out_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select `k` representative GO clusters per ontology for a clustering directory "
            "and save `<clustering_dir>/significant<k>.json` and `.png`."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "go_clusterings" / "clustering-40-64-128",
        help="GO clustering directory containing clusters.json",
    )
    parser.add_argument(
        "-k",
        "--n-select",
        type=int,
        default=1,
        help="Number of representative clusters to select per ontology (saves significant<k>.json)",
    )
    parser.add_argument(
        "--ontologies",
        nargs="+",
        choices=["mf", "bp", "cc"],
        default=["mf", "bp", "cc"],
        help="Ontologies to select clusters from",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing significant<k>.json/.png files",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_significant_for_clustering_dir(
        clustering_dir=args.clustering_dir,
        n_select=args.n_select,
        ontologies=args.ontologies,
        overwrite=args.overwrite,
    )
