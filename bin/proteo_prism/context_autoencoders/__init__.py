"""
Proteo-PRISM Biological Context Autoencoders (`InterPro` and `Taxallnomy` / `TaxID`).

Incorporates and modularizes the original PDDB (`protein_dimension_db`) autoencoder
architecture, dataset/wrapper classes, one-hot baseline, InterProScan parser, EBI
InterPro API client, training helpers, and non-redundant batch inference pipelines
(`interpro_encode.py` and `taxo_encode.py`).
"""
from proteo_prism.context_autoencoders.autoencoder import (
    AutoEncoderWrapper,
    InterProAutoencoder,
    InterProDataset,
    default_intermediary_len,
    plot_history,
    validate_clusters_in_vocab,
)
from proteo_prism.context_autoencoders.inference import (
    DEFAULT_INTERPRO_MODEL_DIR,
    DEFAULT_TAXID_MODEL_DIR,
    encode_context_table,
    encode_interpro_table,
    encode_taxid_table,
)
try:
    from proteo_prism.context_autoencoders.interpro_api_client import (
        consult_uniprot_ids,
        get_interpro_families,
        get_mf_annots,
    )
except ImportError:  # Omitted in minimal inference-only Model Releases
    consult_uniprot_ids = None  # type: ignore[assignment]
    get_interpro_families = None  # type: ignore[assignment]
    get_mf_annots = None  # type: ignore[assignment]
from proteo_prism.context_autoencoders.interpro_parsing import (
    INTERPRO_TREE_TEXT_URL,
    parse_interpro_raw,
    parsed_interpro_to_data,
)
from proteo_prism.context_autoencoders.onehot_encoder import OneHotEncoder

__all__ = [
    "AutoEncoderWrapper",
    "DEFAULT_INTERPRO_MODEL_DIR",
    "DEFAULT_TAXID_MODEL_DIR",
    "INTERPRO_TREE_TEXT_URL",
    "InterProAutoencoder",
    "InterProDataset",
    "OneHotEncoder",
    "consult_uniprot_ids",
    "default_intermediary_len",
    "encode_context_table",
    "encode_interpro_table",
    "encode_taxid_table",
    "get_interpro_families",
    "get_mf_annots",
    "parse_interpro_raw",
    "parsed_interpro_to_data",
    "plot_history",
    "validate_clusters_in_vocab",
]

