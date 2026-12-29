"""
InterProScan raw TSV parser & hierarchy constants (`data/interpro_api/parsing.py`
and `data/interpro_api/entry_tree.py`) incorporated from PDDB.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

INTERPRO_TREE_TEXT_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/interpro/releases/latest/ParentChildTreeFile.txt"
)

INTERPROSCAN_RAW_COLUMNS = [
    "protein_accession",
    "sequence_md5",
    "sequence_length",
    "analysis",
    "signature_accession",
    "signature_description",
    "start_location",
    "stop_location",
    "score",
    "status",
    "date",
    "accession",
    "desc",
    "go_annotations",
    "pathways_annotations",
]


def parse_interpro_raw(
    input_file: str | Path,
    output_file: str | Path,
    write_header: bool = False,
) -> dict[str, list[str]]:
    """
    Parse one or more comma-separated raw InterProScan TSV files (11–15 columns, where
    column index 0 is protein accession and column index 11 is InterPro accession `IPR...`)
    into a two-column semicolon-joined `<protein_id>\\t<IPR1;IPR2;...>` TSV.
    """
    interpro_annotations: dict[str, set[str]] = {}
    all_input_files = [p.strip() for p in str(input_file).split(",") if p.strip()]
    for input_file_path in all_input_files:
        with open(input_file_path, "r", encoding="utf-8", errors="replace") as fh:
            for rawline in fh:
                stripped = rawline.rstrip("\n")
                if not stripped or stripped.startswith("#"):
                    continue
                line = stripped.split("\t")
                prot_acc = line[0].strip()
                if not prot_acc:
                    continue
                if prot_acc not in interpro_annotations:
                    interpro_annotations[prot_acc] = set()
                ipr_acc = line[11].strip() if len(line) > 11 else ""
                if len(ipr_acc) > 4 and ipr_acc != "-":
                    interpro_annotations[prot_acc].add(ipr_acc)

    sorted_map: dict[str, list[str]] = {}
    with open(output_file, "w", encoding="utf-8") as out_file:
        if write_header:
            out_file.write("ids\tterms\n")
        for protein_accession, annotations in interpro_annotations.items():
            sorted_terms = sorted(annotations)
            sorted_map[protein_accession] = sorted_terms
            annots_list = ";".join(sorted_terms)
            out_file.write(f"{protein_accession}\t{annots_list}\n")
    return sorted_map


def parsed_interpro_to_data(input_file: str | Path):
    """Read a headerless 2-column `<id>\\t<IPR1;IPR2>` TSV into `(ids_array, list_of_term_lists)`."""
    df = pd.read_csv(input_file, sep="\t", header=None, keep_default_na=False)
    ids_list = df[0].values
    raw_data = [str(row).split(";") for row in df[1].values]
    clean_data = [[f.strip() for f in sublist if f.strip()] for sublist in raw_data]
    return ids_list, clean_data

