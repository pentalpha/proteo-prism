"""
Standalone CPU-only PLM download, embedding extraction, and PDDB 2 pooling runner
for Proteo-PRISM (`ESM2` and `Ankh2`).

Mirrors the exact sequence preparation, residue unmasking, layer-wise max-head
attention aggregation, and pooling mathematics (`mean`, `parti`, `std`, `max`, etc.)
from PDDB 2 (`knowledgebase/projects/protein_dimension_db/bin/plm_runner` and
`fasta_filter_by_len.py`), adapted to run 100% on CPU in FP32 and emit per-pooling
Parquet files matching `data/pddb2/<plm_tag>.<pooling>.parquet`:
    Schema({'id': String, '<pooling>': Array(Float32, shape=(hidden_dim,))})
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import gzip
import os
from pathlib import Path
import re
import time
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")

import numpy as np
import polars as pl
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "data" / "plm_models"
DEFAULT_MAX_PROTEIN_LEN = 1800
DEFAULT_MAX_TOKENS_PER_BATCH = 1800
DEFAULT_POOLINGS: tuple[str, ...] = ("mean", "parti", "std", "max")


# ==============================================================================
# 1. Exact PDDB 2 Pooling Functions (`plm_runner/poolings.py`)
# ==============================================================================


def mean_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return np.vstack([np.mean(emb, axis=0) for emb in emb_list])


def max_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return np.vstack([np.max(emb, axis=0) for emb in emb_list])


def std_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return np.vstack([np.std(emb, axis=0) for emb in emb_list])


def norm_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return np.vstack([np.linalg.norm(emb, ord=2, axis=0) for emb in emb_list])


def softmax_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    pooled_results = []
    for emb in emb_list:
        max_emb = np.max(emb, axis=0, keepdims=True)
        exp_emb = np.exp(emb - max_emb)
        pooled = np.squeeze(max_emb, axis=0) + np.log(np.mean(exp_emb, axis=0))
        pooled_results.append(pooled)
    return np.vstack(pooled_results)


def _k_max_pooling_core(emb_list: list[np.ndarray], percentage: float) -> np.ndarray:
    pooled_results = []
    hidden_dim = emb_list[0].shape[1]
    k = max(1, int(round(hidden_dim * percentage)))
    for emb in emb_list:
        seq_len = emb.shape[0]
        actual_k = min(k, seq_len)
        if actual_k < seq_len:
            kth = seq_len - actual_k
            partitioned = np.partition(emb, kth, axis=0)
            top_k_values = partitioned[kth:, :]
        else:
            top_k_values = emb
        pooled_results.append(np.mean(top_k_values, axis=0))
    return np.vstack(pooled_results)


def k4p_max_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return _k_max_pooling_core(emb_list, 0.04)


def k8p_max_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return _k_max_pooling_core(emb_list, 0.08)


def k16p_max_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return _k_max_pooling_core(emb_list, 0.16)


def k32p_max_pooling(emb_list: list[np.ndarray]) -> np.ndarray:
    return _k_max_pooling_core(emb_list, 0.32)


def _pagerank(
    A: np.ndarray,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Compute PageRank centrality for a directed residue attention matrix (FP64)."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Attention matrix must be square, got {A.shape}")

    L = A.shape[0]
    if L == 0:
        return np.array([], dtype=np.float64)
    if L == 1:
        return np.ones(1, dtype=np.float64)

    A = np.maximum(A, 0.0)
    row_sums = A.sum(axis=1)
    dangling = row_sums == 0
    A = A / np.maximum(row_sums[:, None], np.finfo(np.float64).tiny)
    if np.any(dangling):
        A[dangling, :] = 1.0 / L

    p = np.full(L, 1.0 / L, dtype=np.float64)
    teleport = (1.0 - damping) / L

    for _ in range(max_iter):
        p_next = teleport + damping * (A.T @ p)
        if np.linalg.norm(p_next - p, ord=1) < tol:
            p = p_next
            break
        p = p_next

    p /= p.sum()
    return p


def parti_pooling(
    emb_list: list[np.ndarray],
    attn_list: list[np.ndarray],
    damping: float = 0.85,
) -> np.ndarray:
    """Apply PoolPaRTI (PageRank residue importance weighted sum) over a batch."""
    if len(emb_list) != len(attn_list):
        raise ValueError(
            f"Embeddings ({len(emb_list)}) and attention ({len(attn_list)}) lists must match in length."
        )
    results = []
    for X, A in zip(emb_list, attn_list):
        if X.shape[0] == 0:
            continue
        weights = _pagerank(A, damping=damping)
        pooled = weights @ X
        results.append(pooled)
    return np.vstack(results)


POOLERS: dict[str, Callable] = {
    "mean": mean_pooling,
    "max": max_pooling,
    "softmax": softmax_pooling,
    "std": std_pooling,
    "norm": norm_pooling,
    "k4p_max": k4p_max_pooling,
    "k8p_max": k8p_max_pooling,
    "k16p_max": k16p_max_pooling,
    "k32p_max": k32p_max_pooling,
    "parti": parti_pooling,
}


# ==============================================================================
# 2. Exact PDDB 2 FASTA Parsing, Cutting & Token Batching
# ==============================================================================


def parse_fasta_header_id(header_line: str, parse_uniprot_pipe: bool = True) -> str:
    """
    Extract canonical protein ID from a FASTA header line (`>...`), matching PDDB 2's
    `fasta_filter_by_len.py` and `bioinfo_utils/fasta.py`:
      - `>sp|P04637|P53_HUMAN ...` -> `P04637`
      - `>tr|A0A024RBG1|...`       -> `A0A024RBG1`
      - `>P04637|P53_HUMAN`        -> `P04637`
      - `>user_prot_1 description` -> `user_prot_1`
    """
    raw = header_line.lstrip(">").strip()
    if not raw:
        raise ValueError("Encountered empty FASTA header line '>'.")
    if parse_uniprot_pipe and "|" in raw:
        parts = [p.strip() for p in raw.split("|") if p.strip() not in ("", "sp", "tr")]
        if parts:
            return parts[0].split()[0]
    return raw.split()[0]


def truncate_sequence_pddb2(
    seq: str,
    max_protein_len: int | None = DEFAULT_MAX_PROTEIN_LEN,
) -> str:
    """
    Clean whitespace/trailing stop codon `*` and apply PDDB 2's exact long-protein
    N+C terminal concatenation rule (`fasta_filter_by_len.py`):
        when `len(seq) > max_protein_len`, keep `seq[:half] + seq[-half:]` (`half = maxlen // 2`).
    """
    cleaned = re.sub(r"\s+", "", seq).rstrip("*").upper()
    if not cleaned:
        raise ValueError("Encountered empty amino acid sequence after cleaning.")
    if max_protein_len is not None and max_protein_len > 0 and len(cleaned) > max_protein_len:
        half = int(max_protein_len / 2)
        return cleaned[:half] + cleaned[-half:]
    return cleaned


def read_and_prepare_fasta(
    fasta_path: str | Path,
    protein_ids: Iterable[str] | None = None,
    max_proteins: int | None = None,
    max_protein_len: int | None = DEFAULT_MAX_PROTEIN_LEN,
    parse_uniprot_pipe: bool = True,
) -> list[tuple[str, str]]:
    """
    Stream-read a `.fasta` or `.fasta.gz` file, optionally filtering to a target subset
    of protein IDs (`protein_ids`) or capping at `max_proteins`, and applying PDDB 2's
    `max_protein_len = 1800` N+C terminal cutting rule.

    Returns `[(protein_id, prepared_seq), ...]`:
      - If `protein_ids` is provided as an ordered sequence (e.g. `list`/`tuple`),
        preserves the FASTA encounter order of matching records (and stops scanning early
        once all unique requested IDs have been found).
    """
    fpath = Path(fasta_path)
    if not fpath.exists():
        raise FileNotFoundError(f"FASTA file not found: {fpath}")

    wanted_set: set[str] | None = None
    if protein_ids is not None:
        wanted_set = {str(pid).strip() for pid in protein_ids if str(pid).strip()}
        if not wanted_set:
            raise ValueError("`protein_ids` filter was provided, but contained zero non-empty IDs.")

    opener = gzip.open if fpath.name.endswith(".gz") else open
    records: list[tuple[str, str]] = []
    found_ids: set[str] = set()

    cur_id: str | None = None
    keep_cur = False
    seq_chunks: list[str] = []

    def _flush_current() -> bool:
        """Flush current record; return True if we can stop reading early."""
        nonlocal cur_id, keep_cur, seq_chunks
        if cur_id is not None and keep_cur:
            raw_seq = "".join(seq_chunks)
            prep_seq = truncate_sequence_pddb2(raw_seq, max_protein_len=max_protein_len)
            records.append((cur_id, prep_seq))
            found_ids.add(cur_id)
            if max_proteins is not None and len(records) >= max_proteins:
                return True
            if wanted_set is not None and len(found_ids) >= len(wanted_set):
                return True
        return False

    with opener(fpath, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if _flush_current():
                    cur_id = None
                    keep_cur = False
                    seq_chunks = []
                    break
                cur_id = parse_fasta_header_id(line, parse_uniprot_pipe=parse_uniprot_pipe)
                keep_cur = wanted_set is None or (cur_id in wanted_set and cur_id not in found_ids)
                seq_chunks = []
            elif keep_cur:
                stripped = line.strip()
                if stripped:
                    seq_chunks.append(stripped)
        else:
            _flush_current()

    if not records:
        raise ValueError(
            f"No matching protein sequences found in {fpath}"
            + (f" for {len(wanted_set)} requested ID(s)." if wanted_set else ".")
        )

    if wanted_set is not None:
        missing = wanted_set - found_ids
        if missing:
            sample = ", ".join(sorted(missing)[:10])
            print(
                f"[warn] {len(missing)}/{len(wanted_set)} requested protein ID(s) were not found in "
                f"{fpath.name}: {sample}"
            )

    return records


def partition_by_max_len_weight(
    items: Sequence[T],
    max_weight: int,
    len_fn: Callable[[T], int] = len,
    max_items_per_chunk: int | None = None,
) -> list[list[T]]:
    """
    Partition items into contiguous chunks whose computational weight is defined as:
        weight(chunk) = n_proteins * len_of_longest_protein <= max_weight
    (with at least 1 item per chunk if a single item's length exceeds `max_weight`),
    and optionally capped at `max_items_per_chunk` items per chunk.

    Best used on items pre-sorted ascending by sequence length so padding waste is minimized.
    """
    if max_weight <= 0:
        raise ValueError(f"`max_weight` must be positive, got {max_weight}.")
    chunks: list[list[T]] = []
    cur_chunk: list[T] = []
    cur_max_len = 0

    for item in items:
        item_len = int(len_fn(item))
        if not cur_chunk:
            cur_chunk = [item]
            cur_max_len = item_len
            continue

        cand_n = len(cur_chunk) + 1
        cand_max_len = max(cur_max_len, item_len)
        cand_weight = cand_n * cand_max_len
        hit_item_cap = (
            max_items_per_chunk is not None
            and max_items_per_chunk > 0
            and cand_n > max_items_per_chunk
        )

        if cand_weight > max_weight or hit_item_cap:
            chunks.append(cur_chunk)
            cur_chunk = [item]
            cur_max_len = item_len
        else:
            cur_chunk.append(item)
            cur_max_len = cand_max_len

    if cur_chunk:
        chunks.append(cur_chunk)
    return chunks


def batch_by_tokens(
    seqs: Sequence[str],
    max_tokens_per_batch: int = DEFAULT_MAX_TOKENS_PER_BATCH,
    use_padding: bool = True,
) -> list[list[str]]:
    """Exact token-budget batcher from PDDB 2 (`plm_runner/caching.py`)."""
    batches: list[list[str]] = []
    new_batch: list[str] = []
    for seq in seqs:
        if new_batch:
            if use_padding:
                current_batch_len = max(len(s) for s in new_batch) * len(new_batch)
            else:
                current_batch_len = sum(len(s) for s in new_batch)
        else:
            current_batch_len = 0

        if current_batch_len + len(seq) > max_tokens_per_batch:
            if current_batch_len == 0:
                new_batch = [seq]
            else:
                batches.append(new_batch)
                new_batch = [seq]
        else:
            new_batch.append(seq)
    if new_batch:
        batches.append(new_batch)
    return batches


# ==============================================================================
# 3. PLM Model Registry & Clean CPU-Friendly HF Downloader (`ESM2` & `Ankh2`)
# ==============================================================================


@dataclass(frozen=True)
class PLMSpec:
    plm_tag: str
    hf_repo_id: str
    family: str  # "ESM2" | "ANKH2"
    hidden_dim: int
    weights_revision: str = "main"


PLM_REGISTRY: dict[str, PLMSpec] = {
    "esm2_8": PLMSpec(
        plm_tag="esm2_8",
        hf_repo_id="facebook/esm2_t6_8M_UR50D",
        family="ESM2",
        hidden_dim=320,
    ),
    "esm2_35": PLMSpec(
        plm_tag="esm2_35",
        hf_repo_id="facebook/esm2_t12_35M_UR50D",
        family="ESM2",
        hidden_dim=480,
    ),
    "esm2_150": PLMSpec(
        plm_tag="esm2_150",
        hf_repo_id="facebook/esm2_t30_150M_UR50D",
        family="ESM2",
        hidden_dim=640,
    ),
    "esm2_650": PLMSpec(
        plm_tag="esm2_650",
        hf_repo_id="facebook/esm2_t33_650M_UR50D",
        family="ESM2",
        hidden_dim=1280,
    ),
    "esm2_3000": PLMSpec(
        plm_tag="esm2_3000",
        hf_repo_id="facebook/esm2_t36_3B_UR50D",
        family="ESM2",
        hidden_dim=2560,
    ),
    "ankh2_large": PLMSpec(
        plm_tag="ankh2_large",
        hf_repo_id="ElnaggarLab/ankh2-ext2",
        family="ANKH2",
        hidden_dim=1536,
        # Official Hugging Face SFconvertbot safetensors PR (zero-copy mmap on CPU,
        # avoids loading the 2.7 GB decoder weights when instantiating T5EncoderModel).
        weights_revision="refs/pr/2",
    ),
}

PLM_ALIASES: dict[str, str] = {
    # Short names
    "esm2": "esm2_150",
    "esm2-8m": "esm2_8",
    "esm2_8m": "esm2_8",
    "esm2-35m": "esm2_35",
    "esm2_35m": "esm2_35",
    "esm2-150m": "esm2_150",
    "esm2_150m": "esm2_150",
    "esm2-650m": "esm2_650",
    "esm2_650m": "esm2_650",
    "esm2-3b": "esm2_3000",
    "esm2_3b": "esm2_3000",
    "ankh2": "ankh2_large",
    "ankh2-large": "ankh2_large",
    "ankh2-ext2": "ankh2_large",
    "ankh2_ext2": "ankh2_large",
    # Full Hugging Face repo IDs (lowercased)
    "facebook/esm2_t6_8m_ur50d": "esm2_8",
    "facebook/esm2_t12_35m_ur50d": "esm2_35",
    "facebook/esm2_t30_150m_ur50d": "esm2_150",
    "facebook/esm2_t33_650m_ur50d": "esm2_650",
    "facebook/esm2_t36_3b_ur50d": "esm2_3000",
    "elnaggarlab/ankh2-ext2": "ankh2_large",
}


def resolve_plm_spec(model_name_or_tag: str) -> PLMSpec:
    """Resolve a short tag (`esm2_150`, `ankh2_large`), alias (`esm2`, `ankh2`), or HF repo ID."""
    key = model_name_or_tag.strip()
    low = key.lower()
    if low in PLM_REGISTRY:
        return PLM_REGISTRY[low]
    if low in PLM_ALIASES:
        return PLM_REGISTRY[PLM_ALIASES[low]]
    if "esm2" in low:
        safe_tag = re.sub(r"[^a-z0-9_]+", "_", low.split("/")[-1]).strip("_")
        return PLMSpec(plm_tag=safe_tag, hf_repo_id=key, family="ESM2", hidden_dim=0)
    if "ankh2" in low:
        safe_tag = re.sub(r"[^a-z0-9_]+", "_", low.split("/")[-1]).strip("_")
        return PLMSpec(plm_tag=safe_tag, hf_repo_id=key, family="ANKH2", hidden_dim=0)
    valid = sorted([*PLM_REGISTRY.keys(), "esm2", "ankh2"])
    raise ValueError(
        f"Unsupported PLM '{model_name_or_tag}'. Proteo-PRISM CPU runner supports ESM2 and Ankh2: {valid}"
    )


def _get_hf_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HFTOKEN")


def _is_local_model_complete(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False
    has_tok = any(
        (model_dir / fn).is_file()
        for fn in ("vocab.txt", "tokenizer.json", "spiece.model")
    )
    has_weights = any(
        (model_dir / fn).is_file()
        for fn in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
    )
    return has_tok and has_weights


def _normalize_t5_encoder_safetensors(model_dir: Path) -> None:
    """
    If `<model_dir>/model.safetensors` was converted from `T5ForConditionalGeneration`
    (e.g. `ElnaggarLab/ankh2-ext2` where `safetensors` stored the tied embedding matrix
    under `decoder.embed_tokens.weight` and recorded `'shared.weight': 'decoder.embed_tokens.weight'`
    in `__metadata__`), rewrite `model.safetensors` cleanly as an encoder-only checkpoint:
      - Restores `shared.weight` explicitly so `T5EncoderModel.from_pretrained` loads 100%
        of trained weights with zero `MISSING` or `UNEXPECTED` keys.
      - Strips unused `decoder.*` and `lm_head.*` tensors (~3 GB disk savings).
    """
    st_path = model_dir / "model.safetensors"
    if not st_path.is_file():
        return

    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta = f.metadata() or {}
        has_decoder_or_lm = any(k.startswith("decoder.") or k.startswith("lm_head.") for k in keys)
        needs_shared = "shared.weight" not in keys and "encoder.embed_tokens.weight" not in keys
        if not needs_shared and not has_decoder_or_lm:
            return

        shared_src_key: str | None = None
        if "shared.weight" in keys:
            shared_src_key = "shared.weight"
        elif "encoder.embed_tokens.weight" in keys:
            shared_src_key = "encoder.embed_tokens.weight"
        elif meta.get("shared.weight") in keys:
            shared_src_key = meta["shared.weight"]
        elif meta.get("encoder.embed_tokens.weight") in keys:
            shared_src_key = meta["encoder.embed_tokens.weight"]
        elif "decoder.embed_tokens.weight" in keys:
            shared_src_key = "decoder.embed_tokens.weight"

        if shared_src_key is None:
            raise RuntimeError(
                f"Cannot resolve `shared.weight` / `encoder.embed_tokens.weight` in {st_path}."
            )

        print(
            f"[download] Slimming T5 checkpoint to encoder-only safetensors "
            f"(restoring shared.weight <- {shared_src_key}) ...",
            flush=True,
        )
        enc_tensors: dict[str, torch.Tensor] = {
            "shared.weight": f.get_tensor(shared_src_key).contiguous(),
        }
        for k in sorted(keys):
            if k.startswith("encoder.") and k != "encoder.embed_tokens.weight":
                enc_tensors[k] = f.get_tensor(k).contiguous()

    tmp_path = model_dir / "model.safetensors.enc_tmp"
    save_file(
        enc_tensors,
        str(tmp_path),
        metadata={"format": "pt", "encoder.embed_tokens.weight": "shared.weight"},
    )
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, st_path)


def ensure_plm_downloaded(
    model_name_or_tag: str,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    token: str | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
) -> tuple[PLMSpec, Path]:
    """
    Ensure the requested `ESM2` or `Ankh2` model weights and tokenizer files exist locally
    inside `<models_dir>/<plm_tag>/`.

    - If already present locally (and `force_download=False`), performs ZERO network calls
      so offline Slurm CPU compute nodes work seamlessly.
    - When downloading from Hugging Face Hub, fetches ONLY the config/tokenizer files and
      a single weight format (`model.safetensors` preferred over `pytorch_model.bin`, never
      downloading duplicate `.bin` / `.h5` files).
    """
    candidate_path = Path(model_name_or_tag)
    if candidate_path.is_dir() and _is_local_model_complete(candidate_path):
        spec = resolve_plm_spec(candidate_path.name)
        return spec, candidate_path.resolve()

    spec = resolve_plm_spec(model_name_or_tag)
    target_dir = Path(models_dir).resolve() / spec.plm_tag

    if not force_download and _is_local_model_complete(target_dir):
        if spec.family == "ANKH2":
            _normalize_t5_encoder_safetensors(target_dir)
        return spec, target_dir

    if local_files_only:
        raise FileNotFoundError(
            f"Local PLM files for '{spec.plm_tag}' ({spec.hf_repo_id}) are missing or incomplete at "
            f"{target_dir}, and `local_files_only=True` is set. Run "
            f"`python bin/extract_plm_embeddings_cpu.py --download-only --models {spec.plm_tag}` "
            f"on a host with internet access first."
        )

    from huggingface_hub import HfApi, hf_hub_download

    hf_token = _get_hf_token(token)
    target_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=hf_token)

    print(
        f"[download] Resolving Hugging Face repository '{spec.hf_repo_id}' -> {target_dir} ...",
        flush=True,
    )
    main_info = api.model_info(spec.hf_repo_id, revision="main")
    main_files = {s.rfilename for s in main_info.siblings}

    meta_candidates = [
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "vocab.txt",
        "spiece.model",
    ]
    for fname in meta_candidates:
        if fname in main_files:
            hf_hub_download(
                repo_id=spec.hf_repo_id,
                filename=fname,
                revision="main",
                local_dir=str(target_dir),
                token=hf_token,
                force_download=force_download,
            )

    # Prefer `model.safetensors` (either on `main` or `spec.weights_revision`, e.g. SFconvertbot PR)
    downloaded_weights = False
    if "model.safetensors" in main_files:
        print(f"[download] Fetching model.safetensors from {spec.hf_repo_id}@main ...", flush=True)
        hf_hub_download(
            repo_id=spec.hf_repo_id,
            filename="model.safetensors",
            revision="main",
            local_dir=str(target_dir),
            token=hf_token,
            force_download=force_download,
        )
        downloaded_weights = True
    elif spec.weights_revision != "main":
        rev_info = api.model_info(spec.hf_repo_id, revision=spec.weights_revision)
        rev_files = {s.rfilename for s in rev_info.siblings}
        if "model.safetensors" in rev_files:
            print(
                f"[download] Fetching model.safetensors from {spec.hf_repo_id}@{spec.weights_revision} ...",
                flush=True,
            )
            hf_hub_download(
                repo_id=spec.hf_repo_id,
                filename="model.safetensors",
                revision=spec.weights_revision,
                local_dir=str(target_dir),
                token=hf_token,
                force_download=force_download,
            )
            downloaded_weights = True

    if not downloaded_weights:
        if "pytorch_model.bin" in main_files:
            print(f"[download] Fetching pytorch_model.bin from {spec.hf_repo_id}@main ...", flush=True)
            hf_hub_download(
                repo_id=spec.hf_repo_id,
                filename="pytorch_model.bin",
                revision="main",
                local_dir=str(target_dir),
                token=hf_token,
                force_download=force_download,
            )
        else:
            raise FileNotFoundError(
                f"Could not find `model.safetensors` or `pytorch_model.bin` in {spec.hf_repo_id}."
            )

    if not _is_local_model_complete(target_dir):
        raise RuntimeError(f"Downloaded PLM directory {target_dir} failed completeness check.")

    if spec.family == "ANKH2":
        _normalize_t5_encoder_safetensors(target_dir)

    print(f"[download] Ready: '{spec.plm_tag}' cached at {target_dir}", flush=True)
    return spec, target_dir


# ==============================================================================
# 4. Pure-CPU PLM Extractors (`ESM2CPUModel` & `Ankh2CPUModel`)
# ==============================================================================


def _aggregate_max_attention_cpu(attentions: Sequence[torch.Tensor]) -> np.ndarray:
    """
    Exact layer-wise max-over-heads attention pooling from PDDB 2 (`plm_model_lib.py`):
      For each layer tensor `(Batch, Heads, L_pad, L_pad)`:
        1. Cast to FP32 and take `.amax(dim=1)` across heads
        2. Elementwise `torch.max` across all layers
      Returns `(Batch, L_pad, L_pad)` float32 NumPy array.
    """
    pooled_attention: torch.Tensor | None = None
    attentions_list = list(attentions)
    while attentions_list:
        layer_attn = attentions_list.pop(0)
        layer_max = layer_attn.detach().cpu().to(torch.float32).amax(dim=1)
        del layer_attn
        if pooled_attention is None:
            pooled_attention = layer_max
        else:
            pooled_attention = torch.max(pooled_attention, layer_max)
    assert pooled_attention is not None
    return pooled_attention.numpy()


class BaseCPUPLM:
    """Base CPU-only PLM runner providing token-budget batched extraction and pooling."""

    def __init__(
        self,
        spec: PLMSpec,
        model_dir: Path,
        n_threads: int | None = None,
        prefix: str | None = None,
    ) -> None:
        self.spec = spec
        self.model_dir = Path(model_dir)
        self.device = torch.device("cpu")
        self.prefix = prefix
        if n_threads is not None and n_threads > 0:
            torch.set_num_threads(int(n_threads))
        self.hidden_dim: int = spec.hidden_dim

    def extract_batch(
        self,
        seqs: list[str],
        need_attentions: bool = True,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        raise NotImplementedError

    def embed_sequences(
        self,
        seqs: Sequence[str],
        poolings: Sequence[str] = DEFAULT_POOLINGS,
        max_tokens_per_batch: int = DEFAULT_MAX_TOKENS_PER_BATCH,
        show_progress: bool = True,
        batch_weight_mode: str = "max_len_product",
        precomputed: dict[str, dict[str, np.ndarray]] | None = None,
        should_checkpoint: Callable[[], bool] | None = None,
        checkpoint_cb: Callable[[dict[str, dict[str, np.ndarray]]], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Embed a sequence list on CPU and return `{pooling_name: float32_matrix (N, D)}`
        aligned 1-to-1 with `seqs`. Deduplicates identical sequences automatically and
        sorts unique sequences by length before batching to minimize CPU padding overhead.

        `batch_weight_mode`:
          - `"max_len_product"` (default): exact padded tensor weight
            `n_proteins * len_of_longest_protein <= max_tokens_per_batch`.
          - `"pddb2_tokens"`: legacy PDDB 2 incremental heuristic (`batch_by_tokens`).
        """
        unknown_poolings = [p for p in poolings if p not in POOLERS]
        if unknown_poolings:
            raise ValueError(
                f"Unknown pooling(s) {unknown_poolings}. Supported poolings: {sorted(POOLERS.keys())}"
            )
        if not seqs:
            return {p: np.empty((0, self.hidden_dim), dtype=np.float32) for p in poolings}

        # Deduplicate sequences and sort unique sequences by length (shortest -> longest)
        # `precomputed` (resume from a time-based partial checkpoint) maps seq -> {pooling: vec}.
        # `should_checkpoint()` is polled after every forward batch (also serves as a heartbeat);
        # when it returns True, `checkpoint_cb(all_results_so_far)` persists partial progress.
        results: dict[str, dict[str, np.ndarray]] = dict(precomputed or {})
        unique_seqs = sorted(set(seqs), key=len)
        todo_seqs = [s for s in unique_seqs if s not in results]
        if batch_weight_mode == "max_len_product":
            batches = partition_by_max_len_weight(
                todo_seqs,
                max_weight=max_tokens_per_batch,
                len_fn=len,
            )
        elif batch_weight_mode == "pddb2_tokens":
            batches = batch_by_tokens(
                todo_seqs,
                max_tokens_per_batch=max_tokens_per_batch,
                use_padding=True,
            )
        else:
            raise ValueError(f"Invalid `batch_weight_mode`: {batch_weight_mode!r}")
        need_attentions = "parti" in poolings

        iterator: Iterable[list[str]] = batches
        if show_progress:
            from tqdm import tqdm

            iterator = tqdm(
                batches,
                desc=f"CPU {self.spec.plm_tag} ({len(unique_seqs)} unique seqs)",
            )

        for batch in iterator:
            unpadded_embs, unpadded_attns = self.extract_batch(
                batch,
                need_attentions=need_attentions,
            )
            for p in poolings:
                pool_fn = POOLERS[p]
                if p == "parti":
                    assert unpadded_attns is not None
                    pooled_batch = pool_fn(unpadded_embs, unpadded_attns)
                else:
                    pooled_batch = pool_fn(unpadded_embs)
                pooled_batch = np.asarray(pooled_batch, dtype=np.float32)
                for b_i, s in enumerate(batch):
                    results.setdefault(s, {})[p] = pooled_batch[b_i]
            if should_checkpoint is not None and should_checkpoint() and checkpoint_cb is not None:
                checkpoint_cb(results)

        # Gather back into exact input `seqs` order `(N, D)`
        out: dict[str, np.ndarray] = {}
        for p in poolings:
            out[p] = np.stack([results[s][p] for s in seqs]).astype(np.float32, copy=False)
            if self.hidden_dim <= 0:
                self.hidden_dim = int(out[p].shape[1])
        return out


class ESM2CPUModel(BaseCPUPLM):
    """
    Pure-CPU adaptation of PDDB 2's `GenericHFPLM` for `facebook/esm2_*` models:
      - `AutoModelForMaskedLM(..., attn_implementation="eager")` on `torch.device("cpu")` in FP32
      - Last hidden state `outputs.hidden_states[-1]`
      - Layer-wise max-head attention pooling + special-token unmasking
    """

    def __init__(
        self,
        spec: PLMSpec,
        model_dir: Path,
        n_threads: int | None = None,
    ) -> None:
        super().__init__(spec=spec, model_dir=model_dir, n_threads=n_threads)
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self.model = AutoModelForMaskedLM.from_pretrained(
            str(self.model_dir),
            attn_implementation="eager",
            dtype=torch.float32,
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.hidden_dim = int(self.model.config.hidden_size)
        # Exclude <cls>, <pad>, <eos>, <mask> while keeping <unk> as a residue position
        # if a rare IUPAC character (e.g. 'J') appears in a user FASTA sequence.
        unk_set = {self.tokenizer.unk_token_id} if self.tokenizer.unk_token_id is not None else set()
        self.non_residue_special_ids = set(self.tokenizer.all_special_ids) - unk_set

    def extract_batch(
        self,
        seqs: list[str],
        need_attentions: bool = True,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        clean_seqs = [s.replace(",", "") for s in seqs]
        expected_lens = [len(s) for s in clean_seqs]

        tokenized = self.tokenizer(clean_seqs, return_tensors="pt", padding=True)
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=need_attentions,
                output_hidden_states=True,
            )

        embeddings_np = outputs.hidden_states[-1].detach().cpu().to(torch.float32).numpy()
        pooled_attention_np: np.ndarray | None = None
        if need_attentions:
            pooled_attention_np = _aggregate_max_attention_cpu(outputs.attentions)
            outputs.attentions = None

        unpadded_embeddings: list[np.ndarray] = []
        unpadded_attentions: list[np.ndarray] | None = [] if need_attentions else None
        input_id_list = input_ids.tolist()

        for i, exp_len in enumerate(expected_lens):
            residue_idx = [
                idx
                for idx, token_id in enumerate(input_id_list[i])
                if token_id not in self.non_residue_special_ids
            ]
            if len(residue_idx) != exp_len:
                raise AssertionError(
                    f"[ESM2CPUModel] Residue mask length mismatch at batch seq {i}: "
                    f"expected {exp_len}, got {len(residue_idx)}."
                )
            unpadded_embeddings.append(embeddings_np[i, residue_idx, :])
            if need_attentions and pooled_attention_np is not None and unpadded_attentions is not None:
                unpadded_attentions.append(
                    pooled_attention_np[i][np.ix_(residue_idx, residue_idx)]
                )

        return unpadded_embeddings, unpadded_attentions


class Ankh2CPUModel(BaseCPUPLM):
    """
    Pure-CPU adaptation of PDDB 2's `ANKHModel` for `ElnaggarLab/ankh2-ext2` (`ankh2_large`):
      - `PreTrainedTokenizerFast` loading `tokenizer.json` directly (preserving exact 1-token-per-residue
        mapping across `transformers 4.x` and `5.x` without spurious SentencePiece `▁` `<unk>` tokens)
      - `T5EncoderModel(..., output_attentions=False, attn_implementation="eager")` on `torch.device("cpu")`
      - `outputs.last_hidden_state` + layer-wise max-head attention pooling across all 48 encoder layers
    """

    def __init__(
        self,
        spec: PLMSpec,
        model_dir: Path,
        n_threads: int | None = None,
        prefix: str | None = None,
    ) -> None:
        super().__init__(spec=spec, model_dir=model_dir, n_threads=n_threads, prefix=prefix)
        from transformers import AutoTokenizer, PreTrainedTokenizerFast, T5EncoderModel

        if (self.model_dir / "tokenizer.json").is_file():
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
            )

        self.model = T5EncoderModel.from_pretrained(
            str(self.model_dir),
            output_attentions=False,
            attn_implementation="eager",
            dtype=torch.float32,
            local_files_only=True,
        )
        # Belt-and-suspenders check: if loaded from an un-slimmed T5ForConditionalGeneration
        # safetensors where `shared.weight` was stored under `decoder.embed_tokens.weight`,
        # explicitly restore `shared.weight` so token embeddings are never left randomly initialized.
        st_path = self.model_dir / "model.safetensors"
        if st_path.is_file():
            from safetensors import safe_open

            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                meta = f.metadata() or {}
                if "shared.weight" not in keys and "encoder.embed_tokens.weight" not in keys:
                    alias_key = meta.get("shared.weight") or "decoder.embed_tokens.weight"
                    if alias_key in keys:
                        with torch.no_grad():
                            self.model.shared.weight.copy_(f.get_tensor(alias_key).to(torch.float32))
                            self.model.encoder.embed_tokens = self.model.shared

        self.model.to(self.device)
        self.model.eval()
        self.hidden_dim = int(self.model.config.d_model)
        unk_set = {self.tokenizer.unk_token_id} if self.tokenizer.unk_token_id is not None else set()
        self.non_residue_special_ids = set(self.tokenizer.all_special_ids) - unk_set

    def extract_batch(
        self,
        seqs: list[str],
        need_attentions: bool = True,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        clean_seqs = [s.replace(",", "") for s in seqs]
        seq_words = [list(s) for s in clean_seqs]
        expected_lens = [len(w) for w in seq_words]
        if self.prefix is not None:
            seq_words = [[self.prefix] + w for w in seq_words]

        tokenized = self.tokenizer(
            seq_words,
            add_special_tokens=True,
            padding=True,
            is_split_into_words=True,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=need_attentions,
            )

        embeddings_np = outputs.last_hidden_state.detach().cpu().to(torch.float32).numpy()
        pooled_attention_np: np.ndarray | None = None
        if need_attentions:
            pooled_attention_np = _aggregate_max_attention_cpu(outputs.attentions)
            outputs.attentions = None

        unpadded_embeddings: list[np.ndarray] = []
        unpadded_attentions: list[np.ndarray] | None = [] if need_attentions else None
        input_id_list = input_ids.tolist()

        for i, exp_len in enumerate(expected_lens):
            residue_idx = [
                idx
                for idx, token_id in enumerate(input_id_list[i])
                if token_id not in self.non_residue_special_ids
            ]
            if self.prefix is not None and len(residue_idx) == exp_len + 1:
                residue_idx = residue_idx[1:]
            if len(residue_idx) != exp_len:
                raise AssertionError(
                    f"[Ankh2CPUModel] Residue mask length mismatch at batch seq {i}: "
                    f"expected {exp_len}, got {len(residue_idx)}."
                )
            unpadded_embeddings.append(embeddings_np[i, residue_idx, :])
            if need_attentions and pooled_attention_np is not None and unpadded_attentions is not None:
                unpadded_attentions.append(
                    pooled_attention_np[i][np.ix_(residue_idx, residue_idx)]
                )

        return unpadded_embeddings, unpadded_attentions


def load_cpu_plm(
    model_name_or_tag: str,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    n_threads: int | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> BaseCPUPLM:
    """Download (if needed) and load an `ESM2` or `Ankh2` model strictly on CPU."""
    spec, local_dir = ensure_plm_downloaded(
        model_name_or_tag=model_name_or_tag,
        models_dir=models_dir,
        token=token,
        local_files_only=local_files_only,
    )
    if spec.family == "ESM2":
        return ESM2CPUModel(spec=spec, model_dir=local_dir, n_threads=n_threads)
    if spec.family == "ANKH2":
        return Ankh2CPUModel(spec=spec, model_dir=local_dir, n_threads=n_threads)
    raise ValueError(f"Unsupported PLM family '{spec.family}' for {model_name_or_tag}")


# ==============================================================================
# 5. End-to-End Parquet Writer Matching `data/pddb2/<plm_tag>.<pooling>.parquet`
# ==============================================================================


def write_pddb2_pooling_parquets(
    protein_ids: Sequence[str],
    pooled_embeddings: dict[str, np.ndarray],
    output_dir: str | Path,
    plm_tag: str,
    combined_parquet: str | Path | None = None,
) -> dict[str, Path]:
    """
    Write per-pooling Parquet files in exact `data/pddb2/` format:
        `<output_dir>/<plm_tag>.<pooling>.parquet`
        Schema({'id': String, '<pooling>': Array(Float32, shape=(D,))})

    Optionally also writes a single multi-pooling feature Parquet (`combined_parquet`)
    compatible with `predict_onnx_metamodel.py --features-parquet`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_list = list(protein_ids)

    written: dict[str, Path] = {}
    combined_cols: dict[str, pl.Series] = {"id": pl.Series("id", ids_list, dtype=pl.String)}

    for pooling, mat in pooled_embeddings.items():
        mat_f32 = np.ascontiguousarray(mat, dtype=np.float32)
        if mat_f32.ndim != 2 or mat_f32.shape[0] != len(ids_list):
            raise ValueError(
                f"Pooling '{pooling}' matrix shape {mat_f32.shape} does not match {len(ids_list)} protein IDs."
            )
        if not np.isfinite(mat_f32).all():
            raise ValueError(f"Non-finite values (NaN/Inf) detected in '{plm_tag}.{pooling}' embeddings.")

        hidden_dim = int(mat_f32.shape[1])
        arr_dtype = pl.Array(pl.Float32, hidden_dim)
        emb_series = pl.Series(pooling, mat_f32, dtype=arr_dtype)

        pq_path = out_dir / f"{plm_tag}.{pooling}.parquet"
        df = pl.DataFrame(
            {
                "id": pl.Series("id", ids_list, dtype=pl.String),
                pooling: emb_series,
            }
        )
        df.write_parquet(pq_path)
        written[pooling] = pq_path
        combined_cols[pooling] = emb_series

    if combined_parquet is not None:
        comb_path = Path(combined_parquet)
        comb_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(combined_cols).write_parquet(comb_path)

    return written


def extract_fasta_to_pddb2_parquets(
    fasta_path: str | Path,
    output_dir: str | Path,
    model_name_or_tag: str = "esm2_150",
    poolings: Sequence[str] = DEFAULT_POOLINGS,
    protein_ids: Iterable[str] | None = None,
    max_proteins: int | None = None,
    max_protein_len: int | None = DEFAULT_MAX_PROTEIN_LEN,
    max_tokens_per_batch: int = DEFAULT_MAX_TOKENS_PER_BATCH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    n_threads: int | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    combined_parquet: str | Path | None = None,
    show_progress: bool = True,
) -> dict[str, Path]:
    """
    High-level CPU pipeline:
      1. Reads user FASTA (or selected protein IDs from a FASTA) and applies PDDB 2's
         1800-aa N+C terminal truncation rule.
      2. Downloads (if not cached) and loads `ESM2` or `Ankh2` on CPU in FP32.
      3. Extracts residue embeddings & max-pooled attention maps and computes PDDB 2 poolings.
      4. Saves `<output_dir>/<plm_tag>.<pooling>.parquet` files with schema
         `{'id': String, '<pooling>': Array(Float32, shape=(D,))}`.
    """
    t0 = time.time()
    records = read_and_prepare_fasta(
        fasta_path=fasta_path,
        protein_ids=protein_ids,
        max_proteins=max_proteins,
        max_protein_len=max_protein_len,
    )
    ids = [pid for pid, _ in records]
    seqs = [seq for _, seq in records]

    plm = load_cpu_plm(
        model_name_or_tag=model_name_or_tag,
        models_dir=models_dir,
        n_threads=n_threads,
        token=token,
        local_files_only=local_files_only,
    )
    try:
        pooled = plm.embed_sequences(
            seqs=seqs,
            poolings=poolings,
            max_tokens_per_batch=max_tokens_per_batch,
            show_progress=show_progress,
        )
        plm_tag = plm.spec.plm_tag
        hidden_dim = plm.hidden_dim
        written = write_pddb2_pooling_parquets(
            protein_ids=ids,
            pooled_embeddings=pooled,
            output_dir=output_dir,
            plm_tag=plm_tag,
            combined_parquet=combined_parquet,
        )
    finally:
        del plm
        gc.collect()

    elapsed = time.time() - t0
    print(
        f"[done] Extracted {len(ids):,} protein(s) x {hidden_dim}d for '{plm_tag}' "
        f"({', '.join(poolings)}) on CPU in {elapsed:.2f}s -> {Path(output_dir)}",
        flush=True,
    )
    return written
