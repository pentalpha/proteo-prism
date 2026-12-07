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


def format_rep_perc_tag(rep_perc: float) -> str:
    pct = round(float(rep_perc) * 100.0, 6)
    return f"rep_{pct:g}pct"


def generate_significant_for_clustering_dir(
    clustering_dir: Path,
    n_select: int | None = None,
    rep_perc: float | None = 0.08,
    ontologies: list[str] | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """
    Compute (or load if already present and not `overwrite`) representative GO clusters
    inside `clustering_dir`:
      - If `rep_perc` is provided (default 0.08 = 8%), selects `ceil(n_clusters * rep_perc)`
        clusters per ontology and saves `significant_rep_<pct>pct.json` & `.png`.
      - Otherwise uses integer `n_select` and saves `significant<k>.json` & `.png`.
    """
    clusters_json_path = clustering_dir / "clusters.json"
    if not clusters_json_path.exists():
        raise FileNotFoundError(f"Missing clusters.json in {clustering_dir}")

    use_rep_perc = rep_perc is not None and n_select is None
    if use_rep_perc:
        assert rep_perc is not None
        stem = f"significant_{format_rep_perc_tag(rep_perc)}"
    else:
        k_int = int(n_select if n_select is not None else 1)
        stem = f"significant{k_int}"

    out_json = clustering_dir / f"{stem}.json"
    out_plot = clustering_dir / f"{stem}.png"
    if out_json.exists() and out_plot.exists() and not overwrite:
        print(f"[skip] {out_json} already exists")
        return out_json, out_plot

    clusters_json = json.loads(clusters_json_path.read_text(encoding="utf-8"))
    selections = select_significant_clusters(
        clusters_json=clusters_json,
        n_select=int(n_select if n_select is not None else 1),
        rep_perc=rep_perc if use_rep_perc else None,
        ontologies=ontologies,
    )

    # Include full cluster objects (with terms) for immediate downstream consumption
    payload = {
        "clustering_name": clustering_dir.name,
        "selection_mode": "rep_perc" if use_rep_perc else "fixed_k",
        "rep_perc": float(rep_perc) if use_rep_perc and rep_perc is not None else None,
        "n_select": int(n_select) if not use_rep_perc and n_select is not None else None,
        "n_selected_by_ontology": {ont: sel.n_selected for ont, sel in selections.items()},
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
        mode_note = f"rep_perc={rep_perc * 100:g}%" if use_rep_perc and rep_perc is not None else f"k={sel.n_selected}"
        print(f"[{ont.upper()}] Selected {sel.n_selected}/{sel.n_total_clusters} clusters ({mode_note}):")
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
            "Select representative GO clusters per ontology (via --rep-perc default 8%, or -k) "
            "and save inside `<clustering_dir>/`."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--clustering-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "go_clusterings" / "clustering-40-20-30",
        help="GO clustering directory containing clusters.json",
    )
    parser.add_argument(
        "--rep-perc",
        type=float,
        default=0.08,
        help="Fraction of clusters per ontology to select (rounded up; default 0.08 = 8%%). Ignored if -k/--n-select is explicitly given.",
    )
    parser.add_argument(
        "-k",
        "--n-select",
        type=int,
        default=None,
        help="Explicit fixed number of representative clusters per ontology (overrides --rep-perc)",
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
        help="Overwrite existing significant*.json/.png files",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_significant_for_clustering_dir(
        clustering_dir=args.clustering_dir,
        n_select=args.n_select,
        rep_perc=None if args.n_select is not None else args.rep_perc,
        ontologies=args.ontologies,
        overwrite=args.overwrite,
    )
