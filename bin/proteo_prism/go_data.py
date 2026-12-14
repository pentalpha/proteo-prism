"""GO graph loading, True-Path propagation, and PDDB 2 term frequency computation."""
from dataclasses import dataclass
from pathlib import Path
import sys

import networkx as nx
import obonet
import polars as pl

ONTOLOGY_CONFIG = {
    "mf": {
        "parquet": "go.mf.parquet",
        "namespace": "molecular_function",
        "root": "GO:0003674",
        "label": "Molecular Function (MF)",
    },
    "bp": {
        "parquet": "go.bp.parquet",
        "namespace": "biological_process",
        "root": "GO:0008150",
        "label": "Biological Process (BP)",
    },
    "cc": {
        "parquet": "go.cc.parquet",
        "namespace": "cellular_component",
        "root": "GO:0005575",
        "label": "Cellular Component (CC)",
    },
}

POSITIVE_EVIDENCE_COLS = ["exp", "phylo", "curated"]
NEGATIVE_EVIDENCE_COLS = ["exp_not", "phylo_not", "curated_not", "derived_not"]
VALID_EVIDENCE_COLS = POSITIVE_EVIDENCE_COLS + NEGATIVE_EVIDENCE_COLS
DEFAULT_EVIDENCE_COLS = POSITIVE_EVIDENCE_COLS


@dataclass
class OntologyTermData:
    ontology: str
    term_freqs: dict[str, int]
    term_ias: dict[str, float]
    term_names: dict[str, str]
    protein_to_terms: dict[str, set[str]]
    eligible_terms: list[str]
    eligible_proteins: list[str]
    total_annotated_proteins: int
    total_present_terms: int
    removed_low_freq: int
    removed_zero_ia: int


def _clean_ontology_edges_fallback(ontology: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Keep only intra-namespace `is_a` and `part_of` edges (mirrors InformationAccretion)."""
    cleaned = ontology.copy()
    to_remove = [
        (u, v, k)
        for u, v, k in cleaned.edges(keys=True)
        if k not in ("is_a", "part_of")
        or cleaned.nodes[u].get("namespace") != cleaned.nodes[v].get("namespace")
    ]
    cleaned.remove_edges_from(to_remove)
    return cleaned


def _import_ia_tool():
    ext_dir = Path(__file__).resolve().parents[2] / "external_tools" / "InformationAccretion"
    if ext_dir.is_dir() and str(ext_dir) not in sys.path:
        sys.path.insert(0, str(ext_dir))
    import ia as ia_tool  # type: ignore[import-not-found]

    return ia_tool


def load_clean_go_graph(obo_path: Path) -> nx.MultiDiGraph:
    """Load GO OBO graph keeping only intra-ontology is_a and part_of edges."""
    raw_graph = obonet.read_obo(str(obo_path), ignore_obsolete=True)
    try:
        ia_tool = _import_ia_tool()
        return ia_tool.clean_ontology_edges(raw_graph)
    except ImportError:
        return _clean_ontology_edges_fallback(raw_graph)


def load_ia_dict(ia_path: Path) -> dict[str, float]:
    """Load GO Information Accretion TSV (<term>\\t<ia>) into a dictionary."""
    df = pl.read_csv(
        ia_path,
        separator="\t",
        has_header=False,
        new_columns=["term", "ia"],
        schema={"term": pl.String, "ia": pl.Float64},
    )
    return dict(zip(df["term"].to_list(), df["ia"].to_list()))


def prepare_ontology_terms(
    ont: str,
    go_graph: nx.MultiDiGraph,
    ia_dict: dict[str, float],
    pddb2_dir: Path,
    min_proteins: int,
    evidence_cols: list[str] | None = None,
) -> OntologyTermData:
    """
    Propagate positive annotations up the GO subontology, compute per-term protein
    frequencies, filter by min_proteins and IA > 0, and determine eligible proteins.
    """
    if ont not in ONTOLOGY_CONFIG:
        raise ValueError(f"Unknown ontology '{ont}'. Expected one of {list(ONTOLOGY_CONFIG)}")

    cfg = ONTOLOGY_CONFIG[ont]
    evidence_cols = evidence_cols or DEFAULT_EVIDENCE_COLS
    ia_tool = _import_ia_tool()
    subont = ia_tool.fetch_aspect(go_graph, cfg["root"])

    valid_nodes = set(subont.nodes)
    term_names = {n: data.get("name", n) for n, data in subont.nodes(data=True)}
    # Precompute inclusive ancestor sets in the subontology (child -> parent edges in obonet)
    simple_dag = nx.DiGraph(subont)
    if nx.is_directed_acyclic_graph(simple_dag):
        ancestors_inclusive: dict[str, set[str]] = {}
        for node in reversed(list(nx.topological_sort(simple_dag))):
            anc: set[str] = {node}
            for parent in simple_dag.successors(node):
                anc.update(ancestors_inclusive[parent])
            ancestors_inclusive[node] = anc
    else:
        ancestors_inclusive = {
            n: set(nx.descendants(subont, n)) | {n} for n in valid_nodes
        }

    parquet_path = pddb2_dir / cfg["parquet"]
    df = pl.read_parquet(parquet_path, columns=["id", *evidence_cols])

    # Keep only rows that have at least one term in any selected evidence column
    non_empty = df.select(
        pl.col("id"),
        pl.concat_list([pl.col(c) for c in evidence_cols]).list.unique().alias("direct_terms"),
    ).filter(pl.col("direct_terms").list.len() > 0)

    term_freqs: dict[str, int] = {}
    protein_to_terms: dict[str, set[str]] = {}

    for prot_id, direct_terms in non_empty.iter_rows():
        propagated: set[str] = set()
        for t in direct_terms:
            if t in ancestors_inclusive:
                propagated.update(ancestors_inclusive[t])
        if not propagated:
            continue
        protein_to_terms[prot_id] = propagated
        for t in propagated:
            term_freqs[t] = term_freqs.get(t, 0) + 1

    total_present_terms = len(term_freqs)
    freq_filtered = [t for t, c in term_freqs.items() if c >= min_proteins]
    removed_low_freq = total_present_terms - len(freq_filtered)

    eligible_terms = [t for t in freq_filtered if ia_dict.get(t, 0.0) > 0.0]
    removed_zero_ia = len(freq_filtered) - len(eligible_terms)

    # Sort eligible terms deterministically by frequency descending, then GO ID
    eligible_terms.sort(key=lambda t: (-term_freqs[t], t))
    eligible_set = set(eligible_terms)

    eligible_proteins: list[str] = []
    filtered_protein_to_terms: dict[str, set[str]] = {}
    for prot_id, terms in protein_to_terms.items():
        kept = terms & eligible_set
        if kept:
            eligible_proteins.append(prot_id)
            filtered_protein_to_terms[prot_id] = kept
    eligible_proteins.sort()

    term_ias = {t: float(ia_dict[t]) for t in eligible_terms}

    return OntologyTermData(
        ontology=ont,
        term_freqs={t: term_freqs[t] for t in eligible_terms},
        term_ias=term_ias,
        term_names={t: term_names.get(t, t) for t in eligible_terms},
        protein_to_terms=filtered_protein_to_terms,
        eligible_terms=eligible_terms,
        eligible_proteins=eligible_proteins,
        total_annotated_proteins=len(protein_to_terms),
        total_present_terms=total_present_terms,
        removed_low_freq=removed_low_freq,
        removed_zero_ia=removed_zero_ia,
    )

