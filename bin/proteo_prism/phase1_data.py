"""
Data loading, PDDB 2 parameter parsing, and Soft-Label + CWA/OWA target matrix
construction for Phase 1 multi-ontology & DeepLoc GBDT training.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import polars as pl

from proteo_prism.gene_ontology import (
    EVIDENCE_GROUP_IMPORTANCE_SEQUENCE,
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.manipulate_y import find_conditional_zeros

# Published RNS minimum negative target ratios from methodological_paper_2026 (Section 3.1)
DEFAULT_RNS_MIN_PERC = {
    "MF": 0.10,
    "BP": 0.19,
    "CC": 0.28,
}


def resolve_ref_config_path(data_dir: Path, filename: str) -> Path:
    """
    Resolve a PDDB 2 reference config file (`best_gbdt_params.csv`, `best_poolings.json`,
    `soft_labeling_best_values.csv`) under `<data_dir>/refs/` first, falling back to
    `<data_dir>/pddb2/` for backward compatibility.
    """
    data_dir = Path(data_dir)
    refs_cand = data_dir / "refs" / filename
    if refs_cand.exists():
        return refs_cand
    pddb2_cand = data_dir / "pddb2" / filename
    if pddb2_cand.exists():
        return pddb2_cand
    return refs_cand


def _resolve_existing_config_file(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        return path
    if path.parent.name == "pddb2":
        alt = path.parent.parent / "refs" / path.name
        if alt.exists():
            return alt
    return path


def _parse_locale_float(val: str | float | int) -> float:
    if isinstance(val, (float, int)):
        return float(val)
    return float(str(val).strip().replace(",", "."))


def load_best_gbdt_params(
    csv_path: Path,
    model_name: str = "facebook/esm2_t30_150M_UR50D",
) -> dict[str, dict]:
    """Load per-task GBDT hyperparameters for `model_name` from `best_gbdt_params.csv`."""
    csv_path = _resolve_existing_config_file(csv_path)
    params_by_task: dict[str, dict] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Original name"].strip() != model_name:
                continue
            task = row["Ontology"].strip().upper()
            parsed_params = json.loads(row["All Parameters"])
            parsed_params["_reference_overall_score"] = _parse_locale_float(row["Overall Score"])
            parsed_params["_param_comb_id"] = int(row["Param comb id"])
            parsed_params["_embed_width"] = int(row["Embed width"])
            params_by_task[task] = parsed_params

    expected = {"MF", "BP", "CC", "DEEPLOC"}
    missing = expected - set(params_by_task.keys())
    if missing:
        raise ValueError(
            f"Model '{model_name}' missing tasks {sorted(missing)} in {csv_path}."
        )
    return params_by_task


def load_soft_labeling_configs(
    csv_path: Path,
    rns_min_perc_map: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Load best soft-label weights per GO ontology from `soft_labeling_best_values.csv`."""
    csv_path = _resolve_existing_config_file(csv_path)
    rns_map = {**DEFAULT_RNS_MIN_PERC, **(rns_min_perc_map or {})}
    soft_by_ont: dict[str, dict[str, float]] = {}

    float_cols = [
        "phylo",
        "curated",
        "conditional_not",
        "Random False Val",
        "curated_not",
        "derived_not",
        "phylo_not",
    ]
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ont = row["Ontology"].strip().upper()
            cfg = {
                "exp": 1.0,
                "exp_not": 0.0,
                "Random Falses Min Perc": float(rns_map.get(ont, 0.15)),
            }
            for col in float_cols:
                cfg[col] = _parse_locale_float(row[col])
            soft_by_ont[ont] = cfg

    return soft_by_ont


def load_best_poolings(json_path: Path) -> dict[str, list[str]]:
    """Load task-specific pooling column lists from `best_poolings.json`."""
    json_path = _resolve_existing_config_file(json_path)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return {k.upper(): [str(p) for p in v] for k, v in raw.items()}


def load_best_extra_features(json_path: Path) -> dict[str, list[str]]:
    """Load task-specific auxiliary feature lists from `best_extra_features.json`."""
    json_path = _resolve_existing_config_file(json_path)
    if not json_path.exists():
        return {
            "MF": ["interpro", "taxid"],
            "BP": ["interpro", "taxid"],
            "CC": ["interpro", "taxid", "physic_core6_5bins"],
            "DEEPLOC": [],
        }
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return {k.upper(): [str(p) for p in v] for k, v in raw.items()}


def load_go_ia_dict(ia_path: Path) -> dict[str, float]:
    ia_dict: dict[str, float] = {}
    with open(ia_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            goid, val = line.split("\t")
            ia_dict[goid] = float(val)
    return ia_dict


class EmbeddingCache:
    """
    Loads ESM2-150M pooling parquets once for the split protein universe and
    assembles task-specific concatenated feature matrices `X` in exact ID order.
    """

    def __init__(self, pddb2_dir: Path, required_poolings: list[str], target_ids: list[str]):
        self.pddb2_dir = pddb2_dir
        self.poolings = sorted(set(required_poolings))

        # Find exact common valid IDs across all required pooling parquets
        common_ids: set[str] = set(target_ids)
        for col in self.poolings:
            p_path = pddb2_dir / f"esm2_150.{col}.parquet"
            if not p_path.exists():
                raise FileNotFoundError(
                    f"Missing embedding file {p_path}. Run `bin/download_data.py --with-embeddings` first."
                )
            valid_ids = (
                pl.scan_parquet(p_path)
                .filter(pl.col("id").is_in(target_ids) & pl.col(col).is_not_null())
                .select("id")
                .collect()["id"]
                .to_list()
            )
            common_ids &= set(valid_ids)

        self.ordered_ids = [pid for pid in target_ids if pid in common_ids]
        self.id_to_row = {pid: idx for idx, pid in enumerate(self.ordered_ids)}

        order_df = pl.DataFrame(
            {"id": self.ordered_ids, "_row_idx": np.arange(len(self.ordered_ids), dtype=np.int32)}
        )

        self.arrays_by_pooling: dict[str, np.ndarray] = {}
        for col in self.poolings:
            p_path = pddb2_dir / f"esm2_150.{col}.parquet"
            df = (
                pl.scan_parquet(p_path)
                .filter(pl.col("id").is_in(self.ordered_ids))
                .collect()
                .unique(subset=["id"], keep="first")
            )
            aligned = order_df.join(df, on="id", how="inner").sort("_row_idx")
            mat = np.stack(aligned[col].to_list()).astype(np.float32, copy=False)
            self.arrays_by_pooling[col] = np.ascontiguousarray(mat)

    def get_features_for_ids(self, ids: list[str], pooling_cols: list[str]) -> tuple[list[str], np.ndarray]:
        kept_ids = [pid for pid in ids if pid in self.id_to_row]
        row_idx = np.array([self.id_to_row[pid] for pid in kept_ids], dtype=np.int64)
        blocks = [self.arrays_by_pooling[col][row_idx] for col in pooling_cols]
        if len(blocks) == 1:
            return kept_ids, blocks[0]
        return kept_ids, np.concatenate(blocks, axis=1)


def build_go_cluster_targets(
    ont: str,
    goids: list[str],
    ordered_ids: list[str],
    pddb2_dir: Path,
    parents_dict_full: dict[str, set[str]],
    children_dict_full: dict[str, set[str]],
    children_dict_direct: dict[str, set[str]],
    soft_cfg: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct `(y_cwa, y_owa, y_soft)` target matrices of shape `(len(ordered_ids), len(goids))`
    following the exact evidence propagation, conflict resolution, and conditional-negative
    rules of `plm_benchmarking/bin/evidence_exploration-1-make_dataset.py`.
    """
    ont_lower = ont.lower()
    parquet_path = pddb2_dir / f"go.{ont_lower}.parquet"
    evicols_to_copy = [
        "exp",
        "exp_not",
        "phylo",
        "phylo_not",
        "curated",
        "curated_not",
        "derived_not",
    ]
    evicols_priority = [*evicols_to_copy, "conditional_not"]

    id_to_row = {pid: idx for idx, pid in enumerate(ordered_ids)}
    goid_to_col = {g: idx for idx, g in enumerate(goids)}
    target_goids_set = set(goids)

    n_prots = len(ordered_ids)
    n_terms = len(goids)

    y_cwa = np.zeros((n_prots, n_terms), dtype=np.float32)
    y_owa = np.full((n_prots, n_terms), np.nan, dtype=np.float32)
    y_soft = np.full((n_prots, n_terms), np.nan, dtype=np.float32)

    # Filter parquet in Polars to proteins in `ordered_ids` that have >=1 valid annotation
    ann_df = (
        pl.scan_parquet(parquet_path)
        .select(["id", *evicols_to_copy])
        .filter(
            pl.col("id").is_in(ordered_ids)
            & pl.any_horizontal([pl.col(c).list.len() > 0 for c in evicols_to_copy])
        )
        .collect()
    )

    owa_vals = {
        "exp": 1.0,
        "phylo": 1.0,
        "curated": 1.0,
        "exp_not": 0.0,
        "phylo_not": 0.0,
        "curated_not": 0.0,
        "derived_not": 0.0,
    }

    for row in ann_df.iter_rows(named=True):
        pid = row["id"]
        row_i = id_to_row.get(pid)
        if row_i is None:
            continue

        expanded: dict[str, set[str]] = {}
        cols_present: list[str] = []
        for col_name in evicols_to_copy:
            items = row[col_name]
            if not items:
                expanded[col_name] = set()
                continue
            cols_present.append(col_name)
            expansion_map = children_dict_full if col_name.endswith("_not") else parents_dict_full
            new_ids: set[str] = set(items)
            for goid in items:
                anc_or_desc = expansion_map.get(goid)
                if anc_or_desc:
                    new_ids.update(anc_or_desc)
            expanded[col_name] = new_ids

        # Deduplicate & resolve conflicts in strict EVIDENCE_GROUP_IMPORTANCE_SEQUENCE order
        for idx_c, col_name in enumerate(cols_present):
            cur_set = expanded[col_name]
            if not cur_set:
                continue
            for next_col in cols_present[idx_c + 1 :]:
                if expanded[next_col]:
                    expanded[next_col] -= cur_set

        all_confirmed = expanded["exp"] | expanded["phylo"] | expanded["curated"]
        all_nots = (
            expanded["exp_not"]
            | expanded["phylo_not"]
            | expanded["curated_not"]
            | expanded["derived_not"]
        )
        expanded["conditional_not"] = find_conditional_zeros(
            all_confirmed,
            all_nots,
            children_dict_direct,
        )

        # Populate target columns in reverse priority so highest-priority evidence always wins
        for evi_type in reversed(evicols_priority):
            hits = expanded[evi_type] & target_goids_set
            if not hits:
                continue
            col_indices = [goid_to_col[g] for g in hits]
            s_val = soft_cfg.get(evi_type)
            if s_val is not None:
                y_soft[row_i, col_indices] = s_val
            if evi_type in owa_vals:
                y_owa[row_i, col_indices] = owa_vals[evi_type]
            if evi_type in ("exp", "phylo", "curated"):
                y_cwa[row_i, col_indices] = 1.0

    return y_cwa, y_owa, y_soft


def build_deeploc_targets(
    ordered_ids: list[str],
    pddb2_dir: Path,
) -> tuple[list[str], list[str], np.ndarray]:
    """
    Filter `ordered_ids` to proteins annotated in `deeploc.parquet` and return
    `(deeploc_ids, category_names, y_matrix)`.
    """
    dl_path = pddb2_dir / "deeploc.parquet"
    dl_df = pl.read_parquet(dl_path)
    categories = [c for c in dl_df.columns if c != "id"]

    sub = dl_df.filter(pl.col("id").is_in(ordered_ids)).unique(subset=["id"], keep="first")
    avail = set(sub["id"].to_list())
    kept_ids = [pid for pid in ordered_ids if pid in avail]

    order_df = pl.DataFrame(
        {"id": kept_ids, "_idx": np.arange(len(kept_ids), dtype=np.int32)}
    )
    aligned = order_df.join(sub, on="id", how="inner").sort("_idx")
    y_mat = aligned.select([pl.col(c).cast(pl.Float32) for c in categories]).to_numpy()
    return kept_ids, categories, np.ascontiguousarray(y_mat, dtype=np.float32)

