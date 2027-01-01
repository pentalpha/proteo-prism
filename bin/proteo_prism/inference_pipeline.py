"""
Unified End-to-End CPU Inference Pipeline for Proteo-PRISM (`bin/predict.py`).

Uses the repository's single-source modules (`plm_cpu_runner`, `context_autoencoders`,
`physic_features`, `onnx_metamodel`, `hierarchical_regularization`) with zero code
duplication, and automatically detects either:
  1. Standalone Model Release layout (`<root>/models/{plm,interpro_autoencoder,taxid_autoencoder,onnx_models}`
     + `<root>/refs/{physic_features_bins.json,go-basic.obo,taxid_lineages.parquet,class_scores.tsv}`)
  2. Development repository layout (`<root>/data/{plm_models,refs,pddb2}` + `<root>/models/`).

Outputs:
  - `<output-dir>/predictions.tsv` (8-column `AGENTS.md` TSV format, filterable by
    `--min-overall-score` and `--min-score`):
      Col 1 (`protein_id`):          Protein ID
      Col 2 (`prediction_score`):    Normalized prediction score (0.0-1.0)
      Col 3 (`task`):                Task name (MF, BP, CC, DEEPLOC)
      Col 4 (`class_code`):          GO or DeepLoc code
      Col 5 (`class_name`):          GO full name (or DeepLoc class name)
      Col 6 (`class_overall_score`): Overall Score of predicted class
      Col 7 (`class_owa_score`):     OWA score of predicted class
      Col 8 (`class_cwa_score`):     CWA score of predicted class
  - `<output-dir>/predictions/<TASK>_predictions.parquet` (wide Float32 matrices)
  - `<output-dir>/features/*.parquet` (cached preprocessed features)
  - `<output-dir>/inference_summary.json`
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from proteo_prism.context_autoencoders import AutoEncoderWrapper, parse_interpro_raw
from proteo_prism.context_autoencoders.inference import (
    _read_id_and_terms_columns,
    encode_non_redundant_terms,
)
from proteo_prism.hierarchical_regularization import (
    PURE_HIERARCHICAL_METHODS,
    _load_obo_cached,
    apply_hierarchical_method,
    build_ontology_dag_index,
    get_missing_ancestor_terms,
)
from proteo_prism.multirel_regularization import apply_stage2_integrative_champion
from proteo_prism.onnx_metamodel import ONNXClusterMetaModel, ONNXExperimentMetaModels

STAGE2_INTEGRATIVE_METHOD = "stage2_integrative"
ALL_PROPAGATION_METHODS: tuple[str, ...] = (STAGE2_INTEGRATIVE_METHOD, *PURE_HIERARCHICAL_METHODS)
from proteo_prism.physic_features import encode_physic_features_from_sequences
from proteo_prism.plm_cpu_runner import (
    DEFAULT_MAX_PROTEIN_LEN,
    DEFAULT_MAX_TOKENS_PER_BATCH,
    POOLERS,
    load_cpu_plm,
    parse_fasta_header_id,
    resolve_plm_spec,
    truncate_sequence_pddb2,
    write_pddb2_pooling_parquets,
)

# Inside `<root>/bin/proteo_prism/inference_pipeline.py`, parents[2] is `<root>`
ROOT_DIR = Path(__file__).resolve().parents[2]
AUX_FEATURE_NAMES = frozenset({"interpro", "taxid", "physic_core6_5bins", "physic_core8_4bins"})


def _first_existing(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


DEFAULT_ONNX_MODELS_DIR = _first_existing(
    ROOT_DIR / "models" / "compact_models",
    ROOT_DIR / "models" / "onnx_models",
)
DEFAULT_PLM_MODELS_DIR = _first_existing(ROOT_DIR / "models" / "plm", ROOT_DIR / "data" / "plm_models")
DEFAULT_INTERPRO_MODEL_DIR = ROOT_DIR / "models" / "interpro_autoencoder"
DEFAULT_TAXID_MODEL_DIR = ROOT_DIR / "models" / "taxid_autoencoder"
DEFAULT_PHYSIC_BINS_JSON = _first_existing(
    ROOT_DIR / "refs" / "physic_features_bins.json",
    ROOT_DIR / "data" / "refs" / "physic_features_bins.json",
    ROOT_DIR / "data" / "pddb2" / "emb.physic_features_bins.json",
)
DEFAULT_GO_OBO_PATH = _first_existing(
    ROOT_DIR / "refs" / "go-basic.obo",
    ROOT_DIR / "data" / "go-basic.obo",
)
DEFAULT_GO_FULL_OBO_PATH = _first_existing(
    ROOT_DIR / "refs" / "go.obo",
    ROOT_DIR / "data" / "go.obo",
)
DEFAULT_TAXID_REF_PATH = _first_existing(
    ROOT_DIR / "refs" / "taxid_lineages.parquet",
    ROOT_DIR / "refs" / "taxid_lineages.tsv",
    ROOT_DIR / "data" / "pddb2" / "taxid.tsv",
)
DEFAULT_CLASS_SCORES_TSV = ROOT_DIR / "refs" / "class_scores.tsv"


@dataclass
class FastaProteinEntry:
    protein_id: str
    full_seq: str
    plm_seq: str
    header_taxid: str | None


@dataclass(frozen=True)
class ClassQualityScores:
    overall_score: float | None
    owa_score: float | None
    cwa_score: float | None


def read_user_fasta_entries(
    fasta_path: str | Path,
    protein_ids: Iterable[str] | None = None,
    max_protein_len: int = DEFAULT_MAX_PROTEIN_LEN,
) -> list[FastaProteinEntry]:
    """
    Read a `.fasta[.gz]` file once, capturing for each protein:
      - `protein_id`: canonical ID
      - `full_seq`: untruncated cleaned sequence (used for physicochemical features)
      - `plm_seq`: 1800-aa N+C terminal cut sequence (used for `ESM2` / `Ankh2` PLM embeddings)
      - `header_taxid`: optional NCBI TaxID parsed from `OX=<id>` in UniProt FASTA headers
    """
    fpath = Path(fasta_path)
    if not fpath.is_file():
        raise FileNotFoundError(f"Input FASTA file not found: {fpath}")

    wanted_set: set[str] | None = None
    if protein_ids is not None:
        wanted_set = {str(x).strip() for x in protein_ids if str(x).strip()}
        if not wanted_set:
            raise ValueError("`protein_ids` filter was empty.")

    opener = gzip.open if fpath.name.endswith(".gz") else open
    entries: list[FastaProteinEntry] = []
    found_ids: set[str] = set()

    cur_id: str | None = None
    cur_ox: str | None = None
    keep_cur = False
    chunks: list[str] = []

    def _flush() -> bool:
        if cur_id is not None and keep_cur:
            raw_seq = re.sub(r"\s+", "", "".join(chunks)).rstrip("*").upper()
            if not raw_seq:
                raise ValueError(f"Protein '{cur_id}' has an empty sequence in {fpath}.")
            plm_s = truncate_sequence_pddb2(raw_seq, max_protein_len=max_protein_len)
            entries.append(
                FastaProteinEntry(
                    protein_id=cur_id,
                    full_seq=raw_seq,
                    plm_seq=plm_s,
                    header_taxid=cur_ox,
                )
            )
            found_ids.add(cur_id)
            if wanted_set is not None and len(found_ids) >= len(wanted_set):
                return True
        return False

    with opener(fpath, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if _flush():
                    break
                cur_id = parse_fasta_header_id(line, parse_uniprot_pipe=True)
                m_ox = re.search(r"\bOX=(\d+)\b", line)
                cur_ox = m_ox.group(1) if m_ox else None
                keep_cur = wanted_set is None or (cur_id in wanted_set and cur_id not in found_ids)
                chunks = []
            elif keep_cur:
                s = line.strip()
                if s:
                    chunks.append(s)
        else:
            _flush()

    if not entries:
        raise ValueError(f"No matching protein sequences found in {fpath}.")
    return entries


def _is_raw_interproscan_tsv(path: Path) -> bool:
    """Auto-detect raw 11-15 column InterProScan TSV vs 2-column `ids\\tterms` table."""
    if path.name.lower().endswith(".parquet"):
        return False
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if not s or s.startswith("#"):
                continue
            cols = s.split("\t")
            return len(cols) >= 11 and cols[2].strip().isdigit()
    return False


def _resolve_interpro_terms_for_ids(
    target_ids: list[str],
    interpro_input: Path | None,
    interpro_raw: bool | None,
    allow_empty_context: bool,
) -> list[str]:
    if interpro_input is None:
        if not allow_empty_context:
            raise ValueError(
                "Selected models require `'interpro'` features, so `--interpro-input` is required "
                "(or pass `--allow-empty-context` to use the empty-domain baseline for all proteins)."
            )
        return [""] * len(target_ids)

    in_path = Path(interpro_input)
    is_raw = _is_raw_interproscan_tsv(in_path) if interpro_raw is None else bool(interpro_raw)
    wanted_set = set(target_ids)

    if is_raw:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as tf:
            tmp_tsv = Path(tf.name)
        try:
            mapping = parse_interpro_raw(in_path, tmp_tsv, write_header=False)
        finally:
            tmp_tsv.unlink(missing_ok=True)
        term_by_id = {pid: ";".join(terms) for pid, terms in mapping.items() if pid in wanted_set}
    else:
        r_ids, r_terms = _read_id_and_terms_columns(
            input_path=in_path,
            id_col=None,
            terms_col=None,
            candidate_id_cols=("ids", "id", "uniprot_id"),
            candidate_terms_cols=("terms", "interpros"),
            protein_ids_filter=wanted_set,
        )
        term_by_id = dict(zip(r_ids, r_terms))

    return [term_by_id.get(pid, "") for pid in target_ids]


def _load_taxid_to_lineage_lookup(
    needed_taxids: set[str],
    taxid_lineage_ref: Path | None,
) -> dict[str, str]:
    if not needed_taxids or taxid_lineage_ref is None or not Path(taxid_lineage_ref).is_file():
        return {}
    ref_p = Path(taxid_lineage_ref)
    if ref_p.name.lower().endswith(".parquet"):
        df = (
            pl.scan_parquet(ref_p)
            .select([pl.col("taxid").cast(pl.String), pl.col("lineage").cast(pl.String)])
            .filter(pl.col("taxid").is_in(needed_taxids))
            .unique(subset=["taxid"], keep="first")
            .collect()
        )
    else:
        df = (
            pl.scan_csv(ref_p, separator="\t", infer_schema_length=0, quote_char=None)
            .select([pl.col("taxid").cast(pl.String), pl.col("lineage").cast(pl.String)])
            .filter(pl.col("taxid").is_in(needed_taxids))
            .unique(subset=["taxid"], keep="first")
            .collect()
        )
    return dict(zip(df["taxid"].to_list(), df["lineage"].to_list()))


def _resolve_taxid_lineages_for_ids(
    entries: list[FastaProteinEntry],
    taxid_input: Path | None,
    default_taxid: str | None,
    default_lineage: str | None,
    taxid_lineage_ref: Path | None,
    allow_empty_context: bool,
) -> list[str]:
    target_ids = [e.protein_id for e in entries]
    wanted_set = set(target_ids)
    lineage_by_id: dict[str, str] = {}
    raw_taxid_by_id: dict[str, str] = {}

    if taxid_input is not None:
        in_p = Path(taxid_input)
        if in_p.name.lower().endswith(".parquet"):
            cols = pl.scan_parquet(in_p).collect_schema().names()
        else:
            sep = "\t" if (".tsv" in in_p.name.lower() or ".tab" in in_p.name.lower()) else ","
            cols = pl.read_csv(in_p, separator=sep, n_rows=1, infer_schema_length=0).columns

        if any(c in cols for c in ("lineage", "taxids")):
            r_ids, r_lins = _read_id_and_terms_columns(
                input_path=in_p,
                id_col=None,
                terms_col=None,
                candidate_id_cols=("uniprot_id", "id", "ids"),
                candidate_terms_cols=("lineage", "taxids"),
                protein_ids_filter=wanted_set,
            )
            lineage_by_id.update(zip(r_ids, r_lins))
        else:
            r_ids, r_tids = _read_id_and_terms_columns(
                input_path=in_p,
                id_col=None,
                terms_col=None,
                candidate_id_cols=("uniprot_id", "id", "ids"),
                candidate_terms_cols=("taxid", "terms"),
                protein_ids_filter=wanted_set,
            )
            for pid, val in zip(r_ids, r_tids):
                if ";" in val:
                    lineage_by_id[pid] = val
                elif val.strip():
                    raw_taxid_by_id[pid] = val.strip()

    for e in entries:
        if e.protein_id not in lineage_by_id and e.protein_id not in raw_taxid_by_id:
            if e.header_taxid:
                raw_taxid_by_id[e.protein_id] = e.header_taxid
            elif default_taxid:
                raw_taxid_by_id[e.protein_id] = str(default_taxid).strip()

    if raw_taxid_by_id:
        lookup = _load_taxid_to_lineage_lookup(set(raw_taxid_by_id.values()), taxid_lineage_ref)
        for pid, tid in raw_taxid_by_id.items():
            lineage_by_id[pid] = lookup.get(tid, tid)

    out_lineages: list[str] = []
    missing_pids: list[str] = []
    for pid in target_ids:
        if pid in lineage_by_id:
            out_lineages.append(lineage_by_id[pid])
        elif default_lineage is not None:
            out_lineages.append(default_lineage)
        elif allow_empty_context:
            out_lineages.append("")
        else:
            missing_pids.append(pid)

    if missing_pids:
        sample = ", ".join(missing_pids[:8])
        raise ValueError(
            f"Missing TaxID/lineage for {len(missing_pids)} protein(s) ({sample}). "
            f"Provide `--taxid-input`, `--default-taxid`, `OX=<taxid>` in FASTA headers, "
            f"or `--allow-empty-context`."
        )
    return out_lineages


def _parse_opt_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() in ("NA", "NAN", "NONE", "NULL"):
            return None
        v = float(s)
    fv = float(v)
    return round(fv, 6) if math.isfinite(fv) else None


def _load_class_scores_lookup(
    class_scores_tsv: Path | None,
    onnx_models_dir: Path,
    models: dict[str, ONNXClusterMetaModel],
) -> tuple[dict[str, ClassQualityScores], dict[str, str]]:
    """
    Load per-class `(overall_score, owa_score, cwa_score)` from `refs/class_scores.tsv`
    (or `<onnx_models_dir>/class_scores.tsv`), with cluster-level fallback from ONNX
    `metadata.json` (`training_provenance`) when `class_scores.tsv` is absent.
    """
    scores_map: dict[str, ClassQualityScores] = {}
    names_from_table: dict[str, str] = {}

    candidates: list[Path] = []
    if class_scores_tsv is not None:
        candidates.append(Path(class_scores_tsv))
    candidates.append(onnx_models_dir / "class_scores.tsv")
    candidates.append(DEFAULT_CLASS_SCORES_TSV)

    for cand in candidates:
        if cand.is_file():
            df = pl.read_csv(cand, separator="\t", infer_schema_length=0, null_values=[])
            cols = set(df.columns)
            code_col = "class_code" if "class_code" in cols else ("term_id" if "term_id" in cols else df.columns[0])
            has_name = "class_name" in cols
            for row in df.iter_rows(named=True):
                code = str(row[code_col]).strip()
                if not code:
                    continue
                if has_name and row.get("class_name"):
                    names_from_table[code] = str(row["class_name"])
                scores_map[code] = ClassQualityScores(
                    overall_score=_parse_opt_float(row.get("overall_score")),
                    owa_score=_parse_opt_float(row.get("owa_score")),
                    cwa_score=_parse_opt_float(row.get("cwa_score")),
                )
            break

    for mm in models.values():
        prov = mm.metadata.get("training_provenance") or {}
        m_dict = prov.get("test_ensemble_metrics") or prov.get("oof_validation_metrics") or {}
        if not m_dict:
            continue
        ov = _parse_opt_float(m_dict.get("Overall Score"))
        ow = _parse_opt_float(m_dict.get("OWA Score"))
        cw = _parse_opt_float(m_dict.get("CWA Score"))
        if ov is None and ow is not None and cw is not None:
            ov = round(0.5 * (ow + cw), 6)
        if ov is None or ow is None or cw is None:
            continue
        fallback_q = ClassQualityScores(overall_score=ov, owa_score=ow, cwa_score=cw)
        for lbl in mm.target_labels:
            if lbl not in scores_map:
                scores_map[lbl] = fallback_q

    return scores_map, names_from_table


def run_end_to_end_cpu_inference(
    fasta_path: str | Path,
    onnx_models_dir: str | Path | None = None,
    output_dir: str | Path = "outputs/predictions",
    *,
    output_tsv: str | Path | None = None,
    interpro_input: str | Path | None = None,
    interpro_raw: bool | None = None,
    taxid_input: str | Path | None = None,
    default_taxid: str | None = None,
    default_lineage: str | None = None,
    taxid_lineage_ref: str | Path | None = DEFAULT_TAXID_REF_PATH,
    allow_empty_context: bool = False,
    tasks: Sequence[str] | None = None,
    clusters: Sequence[str] | None = None,
    protein_ids: Iterable[str] | None = None,
    plm_model_override: str | None = None,
    plm_models_dir: str | Path = DEFAULT_PLM_MODELS_DIR,
    interpro_model_dir: str | Path = DEFAULT_INTERPRO_MODEL_DIR,
    taxid_model_dir: str | Path = DEFAULT_TAXID_MODEL_DIR,
    physic_bins_json: str | Path = DEFAULT_PHYSIC_BINS_JSON,
    obo_path: str | Path = DEFAULT_GO_OBO_PATH,
    go_full_obo_path: str | Path = DEFAULT_GO_FULL_OBO_PATH,
    class_scores_tsv: str | Path | None = None,
    propagation_method: str = STAGE2_INTEGRATIVE_METHOD,
    propagate_missing_ancestors: bool = True,
    min_overall_score: float = 0.0,
    tsv_min_score: float = 0.01,
    max_protein_len: int = DEFAULT_MAX_PROTEIN_LEN,
    forward_chunk_weight: int = DEFAULT_MAX_TOKENS_PER_BATCH,
    onnx_batch_size: int = 16384,
    n_threads: int | None = None,
    local_files_only: bool = False,
    reuse_features: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    if propagation_method not in ALL_PROPAGATION_METHODS:
        raise ValueError(
            f"Unknown `propagation_method={propagation_method!r}`. "
            f"Valid methods: {list(ALL_PROPAGATION_METHODS)}"
        )

    eff_min_overall = float(min_overall_score)
    if eff_min_overall > 1.0:
        if eff_min_overall <= 100.0:
            eff_min_overall = eff_min_overall / 100.0
        else:
            raise ValueError(f"`min_overall_score` must be in [0.0, 1.0] (or 0..100%), got {min_overall_score}")

    resolved_onnx_dir = Path(onnx_models_dir) if onnx_models_dir is not None else DEFAULT_ONNX_MODELS_DIR
    if not resolved_onnx_dir.is_dir():
        raise FileNotFoundError(
            f"ONNX models directory not found at {resolved_onnx_dir}. "
            f"Pass `--onnx-models-dir <path>` explicitly."
        )

    t_total = time.time()
    out_root = Path(output_dir).resolve()
    feat_dir = out_root / "features"
    pred_dir = out_root / "predictions"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    tsv_out_path = Path(output_tsv).resolve() if output_tsv is not None else (out_root / "predictions.tsv")
    tsv_out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Inspect ONNX meta-model collection
    collection = ONNXExperimentMetaModels(
        resolved_onnx_dir,
        tasks=tasks,
        clusters=clusters,
        lazy=True,
        n_threads=n_threads,
    )
    req_all = collection.required_poolings
    req_plm_poolings = [c for c in req_all if c in POOLERS]
    req_aux_features = [c for c in req_all if c in AUX_FEATURE_NAMES]
    unknown_cols = [c for c in req_all if c not in POOLERS and c not in AUX_FEATURE_NAMES]
    if unknown_cols:
        raise ValueError(f"ONNX models requested unsupported feature block(s): {unknown_cols}")

    detected_plm_tags = {mm.plm_tag for mm in collection.models.values() if mm.plm_tag}
    if plm_model_override is None and len(detected_plm_tags) > 1:
        raise ValueError(
            f"ONNX models directory mixes multiple PLM tags {sorted(detected_plm_tags)}; "
            f"filter by `--tasks`/`--clusters` or pass `--plm-model`."
        )
    raw_plm = plm_model_override or (sorted(detected_plm_tags)[0] if detected_plm_tags else "esm2_150")
    plm_tag = resolve_plm_spec(raw_plm).plm_tag
    active_tasks = sorted({mm.task for mm in collection.models.values()})

    print(
        f"[init] Loaded {len(collection.models)} ONNX cluster meta-model(s) across tasks {active_tasks} "
        f"| plm='{plm_tag}' | plm_poolings={req_plm_poolings} | aux_features={req_aux_features}",
        flush=True,
    )

    # 2. Read FASTA once (untruncated sequences for physic features + 1800-cut for PLMs)
    entries = read_user_fasta_entries(
        fasta_path=fasta_path,
        protein_ids=protein_ids,
        max_protein_len=max_protein_len,
    )
    target_ids = [e.protein_id for e in entries]
    n_prots = len(target_ids)
    print(f"[fasta] Prepared {n_prots:,} protein sequence(s) from {Path(fasta_path).name}", flush=True)

    feature_map: dict[str, np.ndarray] = {}

    # 3A. PLM CPU Embeddings (`ESM2` / `Ankh2`)
    if req_plm_poolings:
        can_reuse_plm = reuse_features and all(
            (feat_dir / f"{plm_tag}.{p}.parquet").is_file() for p in req_plm_poolings
        )
        loaded_from_cache = False
        if can_reuse_plm:
            cached_ok = True
            cached_mats: dict[str, np.ndarray] = {}
            for p in req_plm_poolings:
                df_c = pl.read_parquet(feat_dir / f"{plm_tag}.{p}.parquet")
                if df_c["id"].to_list() != target_ids:
                    cached_ok = False
                    break
                s_col = df_c[p]
                cached_mats[p] = (
                    s_col.to_numpy().astype(np.float32, copy=False)
                    if isinstance(s_col.dtype, pl.Array)
                    else np.stack(s_col.to_list()).astype(np.float32, copy=False)
                )
            if cached_ok:
                feature_map.update(cached_mats)
                loaded_from_cache = True
                print(f"[plm] Reusing cached '{plm_tag}' poolings {req_plm_poolings} from {feat_dir}", flush=True)

        if not loaded_from_cache:
            plm = load_cpu_plm(
                model_name_or_tag=plm_tag,
                models_dir=plm_models_dir,
                n_threads=n_threads,
                local_files_only=local_files_only,
            )
            plm_tag = plm.spec.plm_tag
            pooled = plm.embed_sequences(
                seqs=[e.plm_seq for e in entries],
                poolings=req_plm_poolings,
                max_tokens_per_batch=forward_chunk_weight,
                show_progress=show_progress,
                batch_weight_mode="max_len_product",
            )
            write_pddb2_pooling_parquets(
                protein_ids=target_ids,
                pooled_embeddings=pooled,
                output_dir=feat_dir,
                plm_tag=plm_tag,
            )
            feature_map.update(pooled)
            del plm

    # 3B. InterPro Autoencoder (`models/interpro_autoencoder`)
    if "interpro" in req_aux_features:
        ipr_pq = feat_dir / "emb.interpro_autoencoded.parquet"
        reused_ipr = False
        if reuse_features and interpro_input is None and not allow_empty_context and ipr_pq.is_file():
            df_ipr_c = pl.read_parquet(ipr_pq)
            if df_ipr_c["id"].to_list() == target_ids:
                s_emb = df_ipr_c["emb"]
                feature_map["interpro"] = (
                    s_emb.to_numpy().astype(np.float32, copy=False)
                    if isinstance(s_emb.dtype, pl.Array)
                    else np.stack(s_emb.to_list()).astype(np.float32, copy=False)
                )
                reused_ipr = True
                print(f"[autoencoder] Reusing cached InterPro embeddings from {ipr_pq.name}", flush=True)

        if not reused_ipr:
            ipr_terms = _resolve_interpro_terms_for_ids(
                target_ids=target_ids,
                interpro_input=Path(interpro_input) if interpro_input is not None else None,
                interpro_raw=interpro_raw,
                allow_empty_context=allow_empty_context,
            )
            ipr_ae = AutoEncoderWrapper.load(
                interpro_model_dir, device="cpu", n_threads=n_threads, verbose=False
            )
            ipr_mat = encode_non_redundant_terms(ipr_ae, ipr_terms, verbose=False)
            pl.DataFrame(
                {
                    "id": pl.Series("id", target_ids, dtype=pl.String),
                    "emb": pl.Series("emb", ipr_mat, dtype=pl.Array(pl.Float32, int(ipr_mat.shape[1]))),
                    "interpros": pl.Series("interpros", ipr_terms, dtype=pl.String),
                }
            ).write_parquet(ipr_pq)
            feature_map["interpro"] = ipr_mat
            del ipr_ae
            print(f"[autoencoder] Encoded InterPro ({n_prots:,} x {ipr_mat.shape[1]}d) -> {ipr_pq.name}", flush=True)

    # 3C. TaxID Autoencoder (`models/taxid_autoencoder`)
    if "taxid" in req_aux_features:
        tax_pq = feat_dir / "emb.taxid_autoencoded.parquet"
        reused_tax = False
        if (
            reuse_features
            and taxid_input is None
            and default_taxid is None
            and default_lineage is None
            and not allow_empty_context
            and tax_pq.is_file()
        ):
            df_tax_c = pl.read_parquet(tax_pq)
            if df_tax_c["id"].to_list() == target_ids:
                s_emb = df_tax_c["emb"]
                feature_map["taxid"] = (
                    s_emb.to_numpy().astype(np.float32, copy=False)
                    if isinstance(s_emb.dtype, pl.Array)
                    else np.stack(s_emb.to_list()).astype(np.float32, copy=False)
                )
                reused_tax = True
                print(f"[autoencoder] Reusing cached TaxID embeddings from {tax_pq.name}", flush=True)

        if not reused_tax:
            tax_lineages = _resolve_taxid_lineages_for_ids(
                entries=entries,
                taxid_input=Path(taxid_input) if taxid_input is not None else None,
                default_taxid=default_taxid,
                default_lineage=default_lineage,
                taxid_lineage_ref=Path(taxid_lineage_ref) if taxid_lineage_ref is not None else None,
                allow_empty_context=allow_empty_context,
            )
            tax_ae = AutoEncoderWrapper.load(
                taxid_model_dir, device="cpu", n_threads=n_threads, verbose=False
            )
            tax_mat = encode_non_redundant_terms(tax_ae, tax_lineages, verbose=False)
            pl.DataFrame(
                {
                    "id": pl.Series("id", target_ids, dtype=pl.String),
                    "emb": pl.Series("emb", tax_mat, dtype=pl.Array(pl.Float32, int(tax_mat.shape[1]))),
                    "taxids": pl.Series("taxids", tax_lineages, dtype=pl.String),
                }
            ).write_parquet(tax_pq)
            feature_map["taxid"] = tax_mat
            del tax_ae
            print(f"[autoencoder] Encoded TaxID ({n_prots:,} x {tax_mat.shape[1]}d) -> {tax_pq.name}", flush=True)

    # 3D. Full-Length Physicochemical Discretized Features (`physic_core6_5bins` / `core8_4bins`)
    if "physic_core6_5bins" in req_aux_features or "physic_core8_4bins" in req_aux_features:
        phys_pq = feat_dir / "emb.physic_features.parquet"
        phys_map = encode_physic_features_from_sequences(
            id_seq_records=[(e.protein_id, e.full_seq) for e in entries],
            bins_json_path=physic_bins_json,
            out_parquet_path=phys_pq,
        )
        for p_col in ("physic_core6_5bins", "physic_core8_4bins"):
            if p_col in req_aux_features:
                feature_map[p_col] = phys_map[p_col]
        print(f"[physic] Computed full-length discretized physicochemical features -> {phys_pq.name}", flush=True)

    # 4. Run ONNX Cluster Ensemble Meta-Models & Resolve Per-Class Scores
    class_scores_lookup, names_from_scores = _load_class_scores_lookup(
        class_scores_tsv=Path(class_scores_tsv) if class_scores_tsv is not None else None,
        onnx_models_dir=resolved_onnx_dir,
        models=collection.models,
    )
    term_names_lookup: dict[str, str] = dict(names_from_scores)

    raw_by_task: dict[str, list[tuple[list[str], np.ndarray]]] = {}
    for mm in collection.models.values():
        scores = mm.predict(
            feature_map,
            batch_size=onnx_batch_size,
            normalize_go=False,
            return_split_predictions=False,
            stream_splits=True,
        )
        assert isinstance(scores, np.ndarray)
        raw_by_task.setdefault(mm.task, []).append((list(mm.target_labels), scores))
        raw_tnames = mm.metadata.get("output_spec", {}).get("target_names")
        if isinstance(raw_tnames, dict):
            for k, v in raw_tnames.items():
                if v:
                    term_names_lookup[str(k)] = str(v)
        elif isinstance(raw_tnames, (list, tuple)):
            for lbl, tname in zip(mm.target_labels, raw_tnames):
                if tname:
                    term_names_lookup[lbl] = str(tname)
        mm.unload_sessions()

    obo_p = Path(obo_path)
    go_full_obo_p = Path(go_full_obo_path)
    has_go_tasks = any(t in ("MF", "BP", "CC") for t in raw_by_task)
    if has_go_tasks and (propagation_method != "raw" or obo_p.is_file()):
        if propagation_method != "raw" and not obo_p.is_file():
            raise FileNotFoundError(
                f"GO OBO file required for hierarchical propagation '{propagation_method}' not found: {obo_p}"
            )
        if obo_p.is_file():
            go_graph = _load_obo_cached(obo_p)
            for node_id, node_data in go_graph.nodes(data=True):
                if node_id not in term_names_lookup and "name" in node_data:
                    term_names_lookup[str(node_id)] = str(node_data["name"])

    # 5. Global GO Hierarchical Propagation & Export (`predictions.tsv` + `<TASK>_predictions.parquet`)
    # Assemble raw matrix per task first so Stage 2 integrative propagation can couple MF/BP/CC + DeepLoc.
    assembled_raw_by_task: dict[str, tuple[list[str], np.ndarray]] = {}
    for task_name in sorted(raw_by_task.keys()):
        blocks = raw_by_task[task_name]
        col_to_vec: dict[str, np.ndarray] = {}
        for lbls, mat in blocks:
            for j, lbl in enumerate(lbls):
                if lbl not in col_to_vec:
                    col_to_vec[lbl] = mat[:, j]
        modeled_terms = list(col_to_vec.keys())
        y_raw = np.column_stack([col_to_vec[t] for t in modeled_terms]).astype(np.float32, copy=False)
        assembled_raw_by_task[task_name] = (modeled_terms, y_raw)

    stage2_go_results: dict[str, tuple[list[str], list[str], np.ndarray]] = {}
    stage2_info: dict[str, Any] = {}
    effective_prop_method = propagation_method
    if has_go_tasks and propagation_method == STAGE2_INTEGRATIVE_METHOD:
        dl_terms_s2, y_dl_s2 = assembled_raw_by_task.get("DEEPLOC", (None, None))
        quality_map = {
            code: q.cwa_score
            for code, q in class_scores_lookup.items()
            if q.cwa_score is not None
        }
        stage2_go_results, stage2_info = apply_stage2_integrative_champion(
            {t: assembled_raw_by_task[t] for t in ("MF", "BP", "CC") if t in assembled_raw_by_task},
            gobasic_path=obo_p,
            go_obo_path=go_full_obo_p,
            deeploc_terms=dl_terms_s2,
            y_deeploc=y_dl_s2,
            class_quality_map=quality_map if quality_map else None,
            propagate_missing_ancestors=propagate_missing_ancestors,
        )
        print(
            f"[propagate] Stage 2 integrative applied "
            f"(deeploc_cc={stage2_info['applied_deeploc_cc']}, "
            f"go_obo_cross={stage2_info['applied_stage2_multirel']}, "
            f"self_trust_terms={stage2_info['self_trust_terms_used']})",
            flush=True,
        )

    task_stats: dict[str, dict[str, Any]] = {}
    tsv_col1_pid: list[str] = []
    tsv_col2_pred: list[float] = []
    tsv_col3_task: list[str] = []
    tsv_col4_code: list[str] = []
    tsv_col5_name: list[str] = []
    tsv_col6_overall: list[float | None] = []
    tsv_col7_owa: list[float | None] = []
    tsv_col8_cwa: list[float | None] = []

    for task_name in sorted(assembled_raw_by_task.keys()):
        blocks = raw_by_task[task_name]
        modeled_terms, y_raw = assembled_raw_by_task[task_name]

        if task_name in stage2_go_results:
            all_terms, extra_ancestors, y_final = stage2_go_results[task_name]
            applied_prop = STAGE2_INTEGRATIVE_METHOD
        elif task_name in ("MF", "BP", "CC") and propagation_method != "raw":
            extra_ancestors = (
                get_missing_ancestor_terms(obo_p, task_name, modeled_terms)
                if propagate_missing_ancestors
                else []
            )
            all_terms = [*modeled_terms, *extra_ancestors]
            if extra_ancestors:
                zeros_anc = np.zeros((n_prots, len(extra_ancestors)), dtype=np.float32)
                y_in = np.hstack([y_raw, zeros_anc])
                obs_mask = np.zeros(len(all_terms), dtype=bool)
                obs_mask[: len(modeled_terms)] = True
            else:
                y_in = y_raw
                obs_mask = None

            dag = build_ontology_dag_index(obo_p, task_name, all_terms)
            y_final = apply_hierarchical_method(
                y_in,
                method=propagation_method,
                dag=dag,
                observed_mask=obs_mask,
            )
            applied_prop = propagation_method
        else:
            all_terms = modeled_terms
            extra_ancestors = []
            y_final = y_raw
            applied_prop = "none (DEEPLOC)" if task_name == "DEEPLOC" else "raw"

        y_final = np.clip(y_final, np.float32(0.0), np.float32(1.0))

        wide_cols: dict[str, pl.Series] = {"id": pl.Series("id", target_ids, dtype=pl.String)}
        for j, term_id in enumerate(all_terms):
            wide_cols[term_id] = pl.Series(term_id, y_final[:, j], dtype=pl.Float32)
        out_task_pq = pred_dir / f"{task_name}_predictions.parquet"
        tmp_pq = pred_dir / f".{out_task_pq.name}.{os.getpid()}.tmp"
        pl.DataFrame(wide_cols).write_parquet(tmp_pq)
        os.replace(tmp_pq, out_task_pq)

        term_quals: list[ClassQualityScores] = [
            class_scores_lookup.get(t, ClassQualityScores(None, None, None))
            for t in all_terms
        ]
        if eff_min_overall > 0.0:
            qual_ok_mask = np.array(
                [
                    (q.overall_score is not None and q.overall_score >= eff_min_overall)
                    for q in term_quals
                ],
                dtype=bool,
            )
        else:
            qual_ok_mask = np.ones(len(all_terms), dtype=bool)

        n_kept_cols = int(qual_ok_mask.sum())
        for i, pid in enumerate(target_ids):
            row_scores = y_final[i]
            hit_idx = np.flatnonzero((row_scores >= tsv_min_score) & qual_ok_mask)
            if hit_idx.size == 0:
                continue
            order = hit_idx[np.argsort(-row_scores[hit_idx])]
            for j in order.tolist():
                code = all_terms[j]
                q = term_quals[j]
                tsv_col1_pid.append(pid)
                tsv_col2_pred.append(round(float(row_scores[j]), 6))
                tsv_col3_task.append(task_name)
                tsv_col4_code.append(code)
                tsv_col5_name.append(term_names_lookup.get(code, code))
                tsv_col6_overall.append(q.overall_score)
                tsv_col7_owa.append(q.owa_score)
                tsv_col8_cwa.append(q.cwa_score)

        task_stats[task_name] = {
            "n_clusters": len(blocks),
            "n_modeled_terms": len(modeled_terms),
            "n_propagated_ancestor_terms": len(extra_ancestors),
            "n_total_output_terms": len(all_terms),
            "n_terms_meeting_min_overall_score": n_kept_cols,
            "propagation_method": applied_prop,
            "output_parquet": str(out_task_pq),
        }
        print(
            f"[predict {task_name:<7}] {n_prots:,} proteins x {len(all_terms):,} terms "
            f"(modeled={len(modeled_terms):,}, ancestors={len(extra_ancestors):,}, "
            f"kept_tsv_classes={n_kept_cols:,}, prop={applied_prop}) -> {out_task_pq}",
            flush=True,
        )

    # Exact 8-column TSV defined in `AGENTS.md`:
    #   Col 1: Protein ID
    #   Col 2: Normalized prediction score
    #   Col 3: Task name
    #   Col 4: GO or DeepLoc code
    #   Col 5: GO full name
    #   Col 6: Overall Score of predicted class
    #   Cols 7 and 8: OWA and CWA scores of predicted class
    df_tsv = pl.DataFrame(
        {
            "protein_id": pl.Series("protein_id", tsv_col1_pid, dtype=pl.String),
            "prediction_score": pl.Series("prediction_score", tsv_col2_pred, dtype=pl.Float64),
            "task": pl.Series("task", tsv_col3_task, dtype=pl.String),
            "class_code": pl.Series("class_code", tsv_col4_code, dtype=pl.String),
            "class_name": pl.Series("class_name", tsv_col5_name, dtype=pl.String),
            "class_overall_score": pl.Series("class_overall_score", tsv_col6_overall, dtype=pl.Float64),
            "class_owa_score": pl.Series("class_owa_score", tsv_col7_owa, dtype=pl.Float64),
            "class_cwa_score": pl.Series("class_cwa_score", tsv_col8_cwa, dtype=pl.Float64),
        }
    )
    tmp_tsv = tsv_out_path.parent / f".{tsv_out_path.name}.{os.getpid()}.tmp"
    df_tsv.write_csv(tmp_tsv, separator="\t", null_value="NA")
    os.replace(tmp_tsv, tsv_out_path)

    summary = {
        "n_proteins": n_prots,
        "protein_ids": target_ids if n_prots <= 200 else target_ids[:200],
        "plm_tag": plm_tag,
        "required_plm_poolings": req_plm_poolings,
        "required_aux_features": req_aux_features,
        "propagation_method": propagation_method,
        "propagate_missing_ancestors": propagate_missing_ancestors,
        "min_overall_score": eff_min_overall,
        "tsv_min_score": tsv_min_score,
        "n_tsv_rows": int(df_tsv.height),
        "features_dir": str(feat_dir),
        "predictions_tsv": str(tsv_out_path),
        "tasks": task_stats,
        "elapsed_sec": round(time.time() - t_total, 2),
    }
    summary_path = out_root / "inference_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[done] Proteo-PRISM CPU inference complete ({df_tsv.height:,} TSV rows) in "
        f"{summary['elapsed_sec']}s -> {tsv_out_path}",
        flush=True,
    )
    return summary
