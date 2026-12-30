"""
Preparation and fast loading of semi-ready, 1-to-1 row-aligned Parquet datasets
for cross-validation folds and the chronological test set:

1. Feature Parquets (`<split_dir>/prepared_features/<plm_tag>/`):
   - `test.parquet`
   - `fold_<k>_train.parquet` and `fold_<k>_val.parquet` (for k = 0 .. N_SPLITS-1)
   - `deeploc_test.parquet`, `deeploc_fold_<k>_train.parquet`, `deeploc_fold_<k>_val.parquet`
   Each file stores `id` + all pooling columns (`mean`, `parti`, `std`, `max`) as fixed-size
   `Array(Float32, D)` so training scripts selectively read only the columns required by a task.

2. Target Matrix Parquets (`outputs/prepared_targets/<split_name>/<clustering_name>/<cluster_id>/`
   and `outputs/prepared_targets/<split_name>/deeploc/`):
   - `test_targets.parquet`
   - `fold_<k>_train_targets.parquet` and `fold_<k>_val_targets.parquet`
   - `meta.json`
   Stored in the EXACT same protein row sequence as the corresponding feature Parquets,
   enabling zero-join O(1) integration during model training and hyperparameter optimization.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from proteo_prism.gene_ontology import (
    STRICT_BACKBONE_RELATIONS,
    create_ontology_dictionaries,
    create_ontology_dictionaries_full,
)
from proteo_prism.manipulate_y import find_conditional_zeros
from proteo_prism.phase1_data import (
    load_go_ia_dict,
    load_soft_labeling_configs,
    resolve_ref_config_path,
)

PLM_POOLINGS = ["mean", "parti", "std", "max"]
AUX_AUTOENCODED_FILES: dict[str, str] = {
    "interpro": "emb.interpro_autoencoded.parquet",
    "taxid": "emb.taxid_autoencoded.parquet",
    "physic_core6_5bins": "emb.physic_features.parquet",
    "physic_core8_4bins": "emb.physic_features.parquet",
}
DEFAULT_EXTRA_FEATURES = ["interpro", "taxid"]
ALL_POOLINGS = [*PLM_POOLINGS, *DEFAULT_EXTRA_FEATURES]


def prepare_feature_parquets(
    split_dir: Path,
    pddb2_dir: Path,
    plm_tag: str = "esm2_150",
    poolings: list[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Build semi-ready feature Parquets (`test`, `fold_k_train`, `fold_k_val`, plus
    `deeploc_*` subsets) containing all pooling columns (`mean`, `parti`, `std`, `max`)
    in deterministic `id` order.
    """
    poolings = poolings or ALL_POOLINGS
    out_dir = split_dir / "prepared_features" / plm_tag
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_cols = set(existing_manifest.get("poolings", []))
        except Exception:
            existing_cols = set()
        missing_cols = [c for c in poolings if c not in existing_cols]
        if not missing_cols:
            print(f"[skip] Semi-ready feature parquets already exist at {out_dir}")
            return out_dir
        print(
            f"[rebuild] Existing semi-ready feature parquets at {out_dir} are missing "
            f"{missing_cols}; regenerating all splits ..."
        )
        # Preserve already-present columns + include any available aux feature parquets so
        # subsequent runs with other aux features do not trigger another rebuild.
        extra_avail = [
            k for k, fn in AUX_AUTOENCODED_FILES.items()
            if (pddb2_dir / fn).exists() or (pddb2_dir.parent / fn).exists()
        ]
        poolings = list(dict.fromkeys([*existing_cols, *poolings, *extra_avail]))
        # Keep canonical ordering: PLM poolings first, then aux features
        plm_first = [c for c in PLM_POOLINGS if c in poolings]
        rest = [c for c in poolings if c not in plm_first]
        poolings = [*plm_first, *rest]

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    splits_df = pl.read_parquet(
        split_dir / "protein_splits.parquet",
        columns=["id", "partition", "split_id", "has_deeploc"],
    )
    dl_ids = set(
        pl.read_parquet(pddb2_dir / "deeploc.parquet", columns=["id"])["id"].to_list()
    )
    splits_df = splits_df.with_columns(pl.col("id").is_in(dl_ids).alias("in_deeploc"))

    n_splits = int(splits_df.filter(pl.col("partition") == "train")["split_id"].max()) + 1

    # Join all requested PLM pooling & auxiliary autoencoded parquets lazily on `id`
    lf = splits_df.lazy()
    plm_cols_used: list[str] = []
    aux_cols_used: list[tuple[str, int]] = []
    for col in poolings:
        if col in AUX_AUTOENCODED_FILES:
            aux_filename = AUX_AUTOENCODED_FILES[col]
            emb_path = pddb2_dir / aux_filename
            if not emb_path.exists() and (pddb2_dir.parent / aux_filename).exists():
                emb_path = pddb2_dir.parent / aux_filename
            if not emb_path.exists():
                raise FileNotFoundError(
                    f"Missing autoencoded feature parquet {emb_path}. Run `bin/download_data.py` first."
                )
            head_df = pl.scan_parquet(emb_path).head(1).collect()
            raw_col = col if col in head_df.columns else [c for c in head_df.columns if c != "id"][0]
            aux_dim = len(head_df[raw_col][0])
            aux_lf = (
                pl.scan_parquet(emb_path)
                .select(["id", pl.col(raw_col).alias(col)])
                .unique(subset=["id"], keep="first")
            )
            lf = lf.join(aux_lf, on="id", how="left")
            aux_cols_used.append((col, int(aux_dim)))
        else:
            candidates = [
                pddb2_dir / f"{plm_tag}.{col}.parquet",
                pddb2_dir / f"emb.{plm_tag}_{col}.parquet",
                pddb2_dir / f"emb.{plm_tag}.{col}.parquet",
            ]
            emb_path = next((p for p in candidates if p.exists()), candidates[0])
            if not emb_path.exists():
                raise FileNotFoundError(
                    f"Missing embedding parquet {emb_path} (also checked emb.{plm_tag}_{col}.parquet). "
                    f"Run `bin/download_data.py --with-embeddings` first."
                )
            emb_lf = pl.scan_parquet(emb_path).select(["id", col])
            lf = lf.join(emb_lf, on="id", how="inner")
            plm_cols_used.append(col)

    if plm_cols_used:
        lf = lf.drop_nulls(subset=plm_cols_used)
    print(f"Collecting aligned multi-feature table ({poolings}) for split {split_dir.name} ...")
    full_df = lf.collect().unique(subset=["id"], keep="first").sort("id")

    # Fill any hypothetical missing auxiliary row with float32 NaN vector (handled natively by Py-Boost)
    for aux_col, aux_dim in aux_cols_used:
        if full_df[aux_col].null_count() > 0:
            nan_vec = [float("nan")] * aux_dim
            full_df = full_df.with_columns(
                pl.when(pl.col(aux_col).is_null())
                .then(pl.lit(nan_vec, dtype=pl.List(pl.Float32)).list.to_array(aux_dim))
                .otherwise(pl.col(aux_col).cast(pl.Array(pl.Float32, aux_dim)))
                .alias(aux_col)
            )

    # Ensure fixed-width Array(Float32, D) dtype on every pooling column
    cast_exprs = []
    embed_dims: dict[str, int] = {}
    for col in poolings:
        dt = full_df.schema[col]
        if isinstance(dt, pl.Array):
            dim = dt.size
            cast_exprs.append(pl.col(col).cast(pl.Array(pl.Float32, dim)))
        else:
            dim = len(full_df[col][0])
            cast_exprs.append(pl.col(col).list.to_array(dim).cast(pl.Array(pl.Float32, dim)))
        embed_dims[col] = int(dim)
    full_df = full_df.with_columns(cast_exprs)

    feat_cols = ["id", *poolings]
    train_pool = full_df.filter(pl.col("partition") == "train").sort("id")
    test_pool = full_df.filter(pl.col("partition") == "test").sort("id")

    # 1. Test feature parquet (unified Swiss-Prot split universe across GO + DeepLoc)
    test_pool.select(feat_cols).write_parquet(out_dir / "test.parquet")
    dl_test_count = int(test_pool["in_deeploc"].sum())

    # 2. Per-split Train & Validation feature parquets (unified across GO + DeepLoc)
    fold_counts: dict[str, dict[str, int]] = {}
    for k in range(n_splits):
        f_tr = train_pool.filter(pl.col("split_id") != k).sort("id")
        f_va = train_pool.filter(pl.col("split_id") == k).sort("id")
        f_tr.select(feat_cols).write_parquet(out_dir / f"fold_{k}_train.parquet")
        f_va.select(feat_cols).write_parquet(out_dir / f"fold_{k}_val.parquet")

        dl_tr_count = int(f_tr["in_deeploc"].sum())
        dl_va_count = int(f_va["in_deeploc"].sum())

        fold_counts[f"fold_{k}"] = {
            "train_rows": f_tr.height,
            "val_rows": f_va.height,
            "deeploc_train_rows": dl_tr_count,
            "deeploc_val_rows": dl_va_count,
        }
        print(
            f"  [features fold_{k}] train={f_tr.height:,}, val={f_va.height:,} "
            f"(deeploc listed: train={dl_tr_count:,}, val={dl_va_count:,})"
        )

    manifest = {
        "split_name": split_dir.name,
        "plm_tag": plm_tag,
        "poolings": poolings,
        "embed_dims": embed_dims,
        "n_splits": n_splits,
        "total_valid_proteins": full_df.height,
        "train_rows": train_pool.height,
        "test_rows": test_pool.height,
        "deeploc_train_rows": int(train_pool["in_deeploc"].sum()),
        "deeploc_test_rows": dl_test_count,
        "folds": fold_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved semi-ready feature parquets -> {out_dir} ({manifest['elapsed_sec']}s)")
    return out_dir


def _expand_ontology_annotations_once(
    ont_lower: str,
    target_protein_ids: list[str],
    pddb2_dir: Path,
    parents_dict_full: dict[str, set[str]],
    children_dict_full: dict[str, set[str]],
    children_dict_direct: dict[str, set[str]],
) -> dict[str, dict[str, set[str]]]:
    """
    Expand GO annotations (ancestors for positive evidence, descendants for *_not,
    priority conflict resolution, and direct conditional negatives) ONCE for an ontology,
    so multiple clusters of the same ontology can materialize target parquets instantaneously.
    """
    evicols_to_copy = [
        "exp",
        "exp_not",
        "phylo",
        "phylo_not",
        "curated",
        "curated_not",
        "derived_not",
    ]
    parquet_path = pddb2_dir / f"go.{ont_lower}.parquet"
    ann_df = (
        pl.scan_parquet(parquet_path)
        .select(["id", *evicols_to_copy])
        .filter(
            pl.col("id").is_in(target_protein_ids)
            & pl.any_horizontal([pl.col(c).list.len() > 0 for c in evicols_to_copy])
        )
        .collect()
    )

    expanded_by_prot: dict[str, dict[str, set[str]]] = {}
    for row in ann_df.iter_rows(named=True):
        pid = row["id"]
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
        expanded_by_prot[pid] = expanded

    return expanded_by_prot


def _build_matrices_from_expanded(
    ordered_ids: list[str],
    goids: list[str],
    expanded_by_prot: dict[str, dict[str, set[str]]],
    soft_cfg: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    evicols_priority = [
        "exp",
        "exp_not",
        "phylo",
        "phylo_not",
        "curated",
        "curated_not",
        "derived_not",
        "conditional_not",
    ]
    owa_vals = {
        "exp": 1.0,
        "phylo": 1.0,
        "curated": 1.0,
        "exp_not": 0.0,
        "phylo_not": 0.0,
        "curated_not": 0.0,
        "derived_not": 0.0,
    }
    goid_to_col = {g: idx for idx, g in enumerate(goids)}
    target_set = set(goids)
    n_prots = len(ordered_ids)
    n_terms = len(goids)

    y_cwa = np.zeros((n_prots, n_terms), dtype=np.float32)
    y_owa = np.full((n_prots, n_terms), np.nan, dtype=np.float32)
    y_soft = np.full((n_prots, n_terms), np.nan, dtype=np.float32)

    for row_i, pid in enumerate(ordered_ids):
        exp_row = expanded_by_prot.get(pid)
        if exp_row is None:
            continue
        for evi_type in reversed(evicols_priority):
            hits = exp_row[evi_type] & target_set
            if not hits:
                continue
            cols = [goid_to_col[g] for g in hits]
            s_val = soft_cfg.get(evi_type)
            if s_val is not None:
                y_soft[row_i, cols] = s_val
            if evi_type in owa_vals:
                y_owa[row_i, cols] = owa_vals[evi_type]
            if evi_type in ("exp", "phylo", "curated"):
                y_cwa[row_i, cols] = 1.0

    return y_cwa, y_owa, y_soft


def _write_go_target_parquet(
    path: Path,
    ids: list[str],
    y_cwa: np.ndarray,
    y_owa: np.ndarray,
    y_soft: np.ndarray,
) -> None:
    n_terms = y_cwa.shape[1]
    arr_dtype = pl.Array(pl.Float32, n_terms)
    df = pl.DataFrame(
        {
            "id": ids,
            "y_cwa": pl.Series("y_cwa", y_cwa, dtype=arr_dtype),
            "y_owa": pl.Series("y_owa", y_owa, dtype=arr_dtype),
            "y_soft": pl.Series("y_soft", y_soft, dtype=arr_dtype),
        }
    )
    df.write_parquet(path)


def prepare_target_parquets(
    split_dir: Path,
    features_dir: Path,
    clustering_dir: Path,
    data_dir: Path,
    prepared_targets_root: Path,
    cluster_ids_by_ont: dict[str, list[str]] | None = None,
    include_deeploc: bool = True,
    overwrite: bool = False,
) -> Path:
    """
    Build semi-ready target-matrix Parquets aligned 1-to-1 in exact protein sequence
    with `features_dir` (`test.parquet`, `fold_<k>_train.parquet`, `fold_<k>_val.parquet`).
    """
    pddb2_dir = data_dir / "pddb2"
    manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
    n_splits = int(manifest["n_splits"])

    clusters_json = json.loads((clustering_dir / "clusters.json").read_text(encoding="utf-8"))
    soft_cfgs = load_soft_labeling_configs(
        resolve_ref_config_path(data_dir, "soft_labeling_best_values.csv")
    )
    go_ia_dict = load_go_ia_dict(data_dir / "go_ia.tsv")

    out_base = prepared_targets_root / split_dir.name / clustering_dir.name
    out_base.mkdir(parents=True, exist_ok=True)

    # Read exact protein ID sequences from the semi-ready feature parquets
    test_ids = pl.read_parquet(features_dir / "test.parquet", columns=["id"])["id"].to_list()
    fold_train_ids = [
        pl.read_parquet(features_dir / f"fold_{k}_train.parquet", columns=["id"])["id"].to_list()
        for k in range(n_splits)
    ]
    fold_val_ids = [
        pl.read_parquet(features_dir / f"fold_{k}_val.parquet", columns=["id"])["id"].to_list()
        for k in range(n_splits)
    ]
    all_unique_ids = sorted(set(test_ids) | set(fold_train_ids[0]) | set(fold_val_ids[0]))

    # Determine which GO clusters need preparation
    to_prepare_by_ont: dict[str, list[dict]] = {}
    for ont_lower in ["mf", "bp", "cc"]:
        if ont_lower not in clusters_json["ontologies"]:
            continue
        all_c = clusters_json["ontologies"][ont_lower]["clusters"]
        wanted_ids = (
            set(cluster_ids_by_ont[ont_lower])
            if cluster_ids_by_ont is not None and ont_lower in cluster_ids_by_ont
            else {c["cluster_id"] for c in all_c}
        )
        missing_c = []
        for c in all_c:
            if c["cluster_id"] not in wanted_ids:
                continue
            c_dir = out_base / c["cluster_id"]
            if (c_dir / "meta.json").exists() and not overwrite:
                try:
                    old_rels = json.loads((c_dir / "meta.json").read_text(encoding="utf-8")).get(
                        "go_expansion_relations"
                    )
                except Exception:
                    old_rels = None
                if old_rels != sorted(STRICT_BACKBONE_RELATIONS):
                    print(
                        f"[WARNING] Targets of {c['cluster_id']} at {c_dir} were expanded with legacy "
                        f"go-basic relations (not only is_a/part_of). Kept untouched; regenerate with "
                        f"overwrite=True (or use a new clustering/split dir) for a strict backbone."
                    )
                else:
                    print(f"[skip] Target matrices for {c['cluster_id']} already exist at {c_dir}")
                continue
            missing_c.append(c)
        if missing_c:
            to_prepare_by_ont[ont_lower] = missing_c

    if to_prepare_by_ont:
        print("Loading GO ontology dictionaries for target matrix expansion ...")
        # Only is_a / part_of may shape y_cwa / y_owa / y_soft (other go-basic relations are
        # reserved for post-processing).
        _, children_dict_direct = create_ontology_dictionaries(
            str(data_dir / "go-basic.obo"), relations=STRICT_BACKBONE_RELATIONS
        )
        parents_dict_full, children_dict_full, _ = create_ontology_dictionaries_full(
            str(data_dir / "go-basic.obo"), relations=STRICT_BACKBONE_RELATIONS
        )

        for ont_lower, cluster_list in to_prepare_by_ont.items():
            t0 = time.time()
            print(
                f"Expanding {ont_lower.upper()} annotations once across {len(all_unique_ids):,} proteins "
                f"for {len(cluster_list)} cluster(s) ..."
            )
            expanded_map = _expand_ontology_annotations_once(
                ont_lower=ont_lower,
                target_protein_ids=all_unique_ids,
                pddb2_dir=pddb2_dir,
                parents_dict_full=parents_dict_full,
                children_dict_full=children_dict_full,
                children_dict_direct=children_dict_direct,
            )
            soft_cfg = soft_cfgs[ont_lower.upper()]

            for c in cluster_list:
                cid = c["cluster_id"]
                terms = list(c["terms"])
                c_dir = out_base / cid
                c_dir.mkdir(parents=True, exist_ok=True)

                # Build full lookup once on `all_unique_ids`, then slice in exact sequence per file!
                id_to_idx = {pid: i for i, pid in enumerate(all_unique_ids)}
                all_cwa, all_owa, all_soft = _build_matrices_from_expanded(
                    ordered_ids=all_unique_ids,
                    goids=terms,
                    expanded_by_prot=expanded_map,
                    soft_cfg=soft_cfg,
                )

                te_idx = np.array([id_to_idx[pid] for pid in test_ids], dtype=np.int64)
                _write_go_target_parquet(
                    c_dir / "test_targets.parquet",
                    test_ids,
                    all_cwa[te_idx],
                    all_owa[te_idx],
                    all_soft[te_idx],
                )

                for k in range(n_splits):
                    tr_ids_k = fold_train_ids[k]
                    va_ids_k = fold_val_ids[k]
                    tr_idx = np.array([id_to_idx[pid] for pid in tr_ids_k], dtype=np.int64)
                    va_idx = np.array([id_to_idx[pid] for pid in va_ids_k], dtype=np.int64)

                    _write_go_target_parquet(
                        c_dir / f"fold_{k}_train_targets.parquet",
                        tr_ids_k,
                        all_cwa[tr_idx],
                        all_owa[tr_idx],
                        all_soft[tr_idx],
                    )
                    _write_go_target_parquet(
                        c_dir / f"fold_{k}_val_targets.parquet",
                        va_ids_k,
                        all_cwa[va_idx],
                        all_owa[va_idx],
                        all_soft[va_idx],
                    )

                meta = {
                    "cluster_id": cid,
                    "ontology": ont_lower.upper(),
                    "n_terms": len(terms),
                    "terms": terms,
                    "weights": [float(go_ia_dict.get(t, 1.0)) for t in terms],
                    "cluster_stats": {
                        k_stat: c[k_stat]
                        for k_stat in (
                            "ia_min",
                            "ia_mean",
                            "ia_max",
                            "freq_min",
                            "freq_mean",
                            "freq_max",
                            "n_proteins",
                        )
                        if k_stat in c
                    },
                    "soft_labeling": soft_cfg,
                    "go_expansion_relations": sorted(STRICT_BACKBONE_RELATIONS),
                }
                (c_dir / "meta.json").write_text(
                    json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                )
                print(f"  Saved target parquets -> {c_dir} ({len(terms)} terms)")
            print(f"  Finished {ont_lower.upper()} target preparation in {time.time() - t0:.1f}s")

    # Prepare DeepLoc semi-ready target parquets aligned 1-to-1 with unified `test`/`fold_*` parquets.
    # Proteins NOT listed in `deeploc.parquet` receive NaN across all 15 columns in `y_owa`/`y_soft`
    # (so they are erased from training via all-NaN filtering and masked in OWA evaluation),
    # and 0.0 in `y_cwa` for Closed-World Assumption evaluation.
    if include_deeploc:
        dl_out_dir = prepared_targets_root / split_dir.name / "deeploc"
        dl_meta_path = dl_out_dir / "meta.json"
        existing_v2 = False
        if dl_meta_path.exists():
            try:
                existing_meta = json.loads(dl_meta_path.read_text(encoding="utf-8"))
                existing_v2 = existing_meta.get("format_version") == 2
            except Exception:
                existing_v2 = False

        if existing_v2 and not overwrite:
            print(f"[skip] DeepLoc target matrices already exist at {dl_out_dir}")
        else:
            dl_out_dir.mkdir(parents=True, exist_ok=True)
            dl_raw = pl.read_parquet(pddb2_dir / "deeploc.parquet").unique(
                subset=["id"], keep="first"
            )
            categories = [c for c in dl_raw.columns if c != "id"]
            n_cats = len(categories)

            def _write_dl_slice(seq_ids: list[str], out_file: Path) -> None:
                order_df = pl.DataFrame(
                    {"id": seq_ids, "_ord": np.arange(len(seq_ids), dtype=np.int32)}
                )
                aligned = order_df.join(dl_raw, on="id", how="left").sort("_ord")
                # Cast nulls (unlisted proteins) to IEEE-754 float32 NaN
                y_owa = (
                    aligned.select([pl.col(c).cast(pl.Float32).fill_null(float("nan")) for c in categories])
                    .to_numpy()
                    .astype(np.float32, copy=False)
                )
                y_cwa = np.nan_to_num(y_owa, nan=0.0).astype(np.float32, copy=False)
                _write_go_target_parquet(out_file, seq_ids, y_cwa, y_owa, y_owa)

            _write_dl_slice(test_ids, dl_out_dir / "test_targets.parquet")
            for k in range(n_splits):
                _write_dl_slice(fold_train_ids[k], dl_out_dir / f"fold_{k}_train_targets.parquet")
                _write_dl_slice(fold_val_ids[k], dl_out_dir / f"fold_{k}_val_targets.parquet")

            dl_meta = {
                "format_version": 2,
                "cluster_id": "deeploc_all",
                "ontology": "DEEPLOC",
                "n_terms": n_cats,
                "terms": categories,
                "weights": [1.0] * n_cats,
            }
            dl_meta_path.write_text(
                json.dumps(dl_meta, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"  Saved unified DeepLoc target parquets (unlisted proteins = NaN) -> "
                f"{dl_out_dir} ({n_cats} categories)"
            )

    return out_base


def load_semi_ready_features(parquet_path: Path, poolings: list[str]) -> tuple[list[str], np.ndarray]:
    """
    Selectively read ONLY `id` + the requested `poolings` columns from a semi-ready
    feature Parquet and return `(ids, X_float32)`.
    """
    df = pl.read_parquet(parquet_path, columns=["id", *poolings])
    ids = df["id"].to_list()
    blocks: list[np.ndarray] = []
    for col in poolings:
        s = df[col]
        if isinstance(s.dtype, pl.Array):
            blocks.append(s.to_numpy().astype(np.float32, copy=False))
        else:
            blocks.append(np.stack(s.to_list()).astype(np.float32, copy=False))
    X = blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)
    if not X.flags.writeable or not X.flags.c_contiguous or X.dtype != np.float32:
        X = np.array(X, dtype=np.float32, copy=True, order="C")
    return ids, X


def load_semi_ready_go_targets(
    parquet_path: Path,
    expected_ids: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load `(ids, y_cwa, y_owa, y_soft)` and optionally assert 1-to-1 ID sequence identity."""
    df = pl.read_parquet(parquet_path)
    ids = df["id"].to_list()
    if expected_ids is not None and ids != expected_ids:
        raise AssertionError(f"Protein sequence mismatch in {parquet_path}!")
    y_cwa = np.ascontiguousarray(df["y_cwa"].to_numpy(), dtype=np.float32)
    y_owa = np.ascontiguousarray(df["y_owa"].to_numpy(), dtype=np.float32)
    y_soft = np.ascontiguousarray(df["y_soft"].to_numpy(), dtype=np.float32)
    return ids, y_cwa, y_owa, y_soft


def load_semi_ready_deeploc_targets(
    parquet_path: Path,
    expected_ids: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Load `(ids, y_cwa, y_owa, y_soft)` for DeepLoc (where proteins not listed in DeepLoc
    have all-NaN rows in `y_owa`/`y_soft` and 0.0 in `y_cwa`).
    """
    df = pl.read_parquet(parquet_path)
    ids = df["id"].to_list()
    if expected_ids is not None and ids != expected_ids:
        raise AssertionError(f"Protein sequence mismatch in {parquet_path}!")
    if "y_owa" in df.columns:
        y_cwa = np.ascontiguousarray(df["y_cwa"].to_numpy(), dtype=np.float32)
        y_owa = np.ascontiguousarray(df["y_owa"].to_numpy(), dtype=np.float32)
        y_soft = np.ascontiguousarray(df["y_soft"].to_numpy(), dtype=np.float32)
        return ids, y_cwa, y_owa, y_soft
    y = np.ascontiguousarray(df["y"].to_numpy(), dtype=np.float32)
    return ids, np.nan_to_num(y, nan=0.0), y, y

