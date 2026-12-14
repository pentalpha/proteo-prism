"""Compute Information Accretion (IA) for GO terms from PDDB 2 using external_tools/InformationAccretion."""
import argparse
import sys
import tempfile
from pathlib import Path

import obonet
import polars as pl


def _import_ia_tool():
    ext_dir = Path(__file__).resolve().parents[1] / "external_tools" / "InformationAccretion"
    if ext_dir.is_dir() and str(ext_dir) not in sys.path:
        sys.path.insert(0, str(ext_dir))
    import ia as ia_tool
    return ia_tool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
ONTOLOGY_TO_ASPECT = {
    "mf": ("go.mf.parquet", "MFO", "molecular_function"),
    "bp": ("go.bp.parquet", "BPO", "biological_process"),
    "cc": ("go.cc.parquet", "CCO", "cellular_component"),
}
DEFAULT_EVIDENCE_COLS = ["exp", "phylo", "curated"]


def build_positive_annotations_df(
    pddb2_dir: Path,
    obo_path: Path,
    evidence_cols: list[str],
) -> pl.DataFrame:
    """Collect unique positive (EntryID, term, aspect) rows present in the GO graph."""
    ia_tool = _import_ia_tool()
    ontology = ia_tool.clean_ontology_edges(obonet.read_obo(str(obo_path), ignore_obsolete=True))
    valid_by_ns: dict[str, set[str]] = {
        "molecular_function": set(),
        "biological_process": set(),
        "cellular_component": set(),
    }
    for node, data in ontology.nodes(data=True):
        ns = data.get("namespace")
        if ns in valid_by_ns:
            valid_by_ns[ns].add(node)

    frames: list[pl.DataFrame] = []
    for ont_key, (parquet_name, aspect, namespace) in ONTOLOGY_TO_ASPECT.items():
        parquet_path = pddb2_dir / parquet_name
        df = pl.read_parquet(parquet_path, columns=["id", *evidence_cols])
        valid_terms = valid_by_ns[namespace]

        merged = (
            df.select(
                pl.col("id").alias("EntryID"),
                pl.concat_list([pl.col(c) for c in evidence_cols]).list.unique().alias("terms"),
            )
            .explode("terms")
            .drop_nulls("terms")
            .rename({"terms": "term"})
            .filter(pl.col("term").is_in(valid_terms))
            .unique()
            .with_columns(pl.lit(aspect).alias("aspect"))
        )
        print(f"[{ont_key.upper()}] {merged.height:,} unique direct annotations across {merged['EntryID'].n_unique():,} proteins")
        frames.append(merged)

    return pl.concat(frames, how="vertical")


def compute_go_ia(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_cols: list[str] | None = None,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    evidence_cols = evidence_cols or DEFAULT_EVIDENCE_COLS
    obo_path = data_dir / "go-basic.obo"
    pddb2_dir = data_dir / "pddb2"
    out_file = output_path or (data_dir / "go_ia.tsv")

    if out_file.exists() and not overwrite:
        print(f"[skip] {out_file} already exists")
        return out_file

    annot_df = build_positive_annotations_df(pddb2_dir=pddb2_dir, obo_path=obo_path, evidence_cols=evidence_cols)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    ia_tool = _import_ia_tool()

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=True) as tmp:
        annot_df.write_csv(tmp.name, separator="\t")
        print(f"Running InformationAccretion (external_tools/InformationAccretion) -> {out_file}")
        ia_tool.run(
            annotation_path=tmp.name,
            output_file_path=str(out_file),
            obo_path=str(obo_path),
            propagate_annotations=True,
            parse_obsolete=False,
        )

    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute GO Information Accretion table from PDDB 2.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing go-basic.obo and pddb2/")
    parser.add_argument("--evidence-cols", nargs="+", default=DEFAULT_EVIDENCE_COLS, help="Positive evidence columns to include")
    parser.add_argument("--outfile", type=Path, default=None, help="Output TSV path (default: <data-dir>/go_ia.tsv)")
    parser.add_argument("--overwrite", action="store_true", help="Recompute even if output file already exists")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compute_go_ia(
        data_dir=args.data_dir,
        evidence_cols=args.evidence_cols,
        output_path=args.outfile,
        overwrite=args.overwrite,
    )

