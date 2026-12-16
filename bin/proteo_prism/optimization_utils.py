from glob import glob
import json

import numpy as np

from proteo_prism.gene_ontology import CWA_DATASET_NAME, OWA_DATASET_NAME, calc_normalized_y_pred
from proteo_prism.custom_statistics import run_statistics, get_sorting_score

r'''
python bin\evidence_exploration-optimize.py N_TARGETS MIN_ANNOTATIONS MAX_TRAIN_PROTEINS Y_DATASET_NAME USE_RANDOM_NEGATIVE_SAMPLING TEST_DIR <[<embedding_path>:col1,col2,...],...> 
'''

def align_predictions_and_test(y_pred, y_pred_ids, y_test_cwa, y_test_owa, y_test_ids):
    """
    Finds the intersection of IDs and reorders the prediction and test matrices
    so that they have the exact same samples in the exact same order.
    """
    # Find common IDs to prevent KeyErrors
    common_ids = set(y_pred_ids).intersection(set(y_test_ids))

    common_ids_perc = len(common_ids) / len(y_pred_ids)
    if common_ids_perc < 0.9:
        #raise ValueError(f"Common IDs percentage is only {common_ids_perc}")
        return None, None, None, None
    
    # Keep the reference order based on y_test_ids
    aligned_ids = [uid for uid in y_test_ids if uid in common_ids]
    
    # Map IDs to their original row indices for $O(1)$ lookups
    pred_id_to_idx = {uid: idx for idx, uid in enumerate(y_pred_ids)}
    test_id_to_idx = {uid: idx for idx, uid in enumerate(y_test_ids)}
    
    # Get the correctly ordered indices
    pred_indices = [pred_id_to_idx[uid] for uid in aligned_ids]
    test_indices = [test_id_to_idx[uid] for uid in aligned_ids]
    
    # Reorder and filter the numpy arrays
    aligned_y_pred = y_pred[pred_indices]
    aligned_y_test_cwa = y_test_cwa[test_indices]
    aligned_y_test_owa = y_test_owa[test_indices]
    
    return aligned_y_pred, aligned_y_test_cwa, aligned_y_test_owa, aligned_ids

def run_eval(datasets_by_ont, y_preds, params_dict, go_ia_dict, parents_dict, children_dict, go_sortings,
            y_tests_np = None):
    eval_metrics = {}

    for ont, datasets_dict in datasets_by_ont.items():
        y_pred_ids = y_preds["id"].to_list()
        
        if ont == 'deeploc':
            y_test_cwa = datasets_dict['test_df']["y"].to_numpy()
            y_test_owa = datasets_dict['test_df']["y"].to_numpy()
            y_test_ids = datasets_dict['test_df']["id"].to_list()
            labels = datasets_dict["targets"]
            weights = np.array([1.0 for t in labels])
        else:
            if y_tests_np:
                y_test_cwa = y_tests_np[ont]["y_test_cwa"]
                y_test_owa = y_tests_np[ont]["y_test_owa"]
                y_test_ids = y_tests_np[ont]["y_test_ids"]
                labels = y_tests_np[ont]["targets"]
            else:
                y_test_cwa = datasets_dict['test_df']["y_"+CWA_DATASET_NAME].to_numpy()
                y_test_owa = datasets_dict['test_df']["y_"+OWA_DATASET_NAME].to_numpy()
                y_test_ids = datasets_dict['test_df']["id"].to_list()
                labels = datasets_dict["targets"]
            weights = np.array([go_ia_dict.get(t, 0) for t in labels])
        print("Labels:", labels)
        print("Weights:", weights)
        all_equal_ids = set(y_pred_ids) == set(y_test_ids)

        y_pred = y_preds[ont].to_numpy()
        if not all_equal_ids:
            intersection_perc = len(set(y_pred_ids).intersection(set(y_test_ids))) / len(y_test_ids)
            if intersection_perc > 0.98:
                print("aligning predictions and test sets because intersection_perc =", intersection_perc)
                y_pred, y_test_cwa, y_test_owa, aligned_ids = align_predictions_and_test(
                    y_pred, y_pred_ids, y_test_cwa, y_test_owa, y_test_ids
                )
            else:
                print("Intersection perc:", intersection_perc, "Error!!!")
                return None
        
        if ont != 'deeploc':
            y_pred_norm = calc_normalized_y_pred(
                y_pred, labels, parents_dict, children_dict, go_sortings[ont.upper()]
            )
        else:
            y_pred_norm = y_pred
        stats_norm = run_statistics(y_pred_norm, y_test_cwa, y_test_owa, weights)
        stats_norm["Sort Score"] = get_sorting_score(stats_norm)
        #print("Normalized stats:", stats_norm)

        for metric_name, metric_val in stats_norm.items():
            eval_metrics[f"{ont.upper()} - {metric_name}"] = metric_val            

    eval_metrics["parameters"] = json.dumps(params_dict, ensure_ascii=False)
    return eval_metrics

go_ia_path = "data/go_ia.tsv"


def evaluate_predictions_filtered(
    y_pred: np.ndarray,
    labels: list[str],
    y_eval_cafa: np.ndarray,
    y_eval_owa: np.ndarray,
    weights: np.ndarray,
    parents_dict: dict | None = None,
    children_dict: dict | None = None,
    go_sortings_ont: dict | None = None,
    is_deeploc: bool = False,
    min_positives: int = 5,
    normalize_go: bool = True,
) -> dict:
    """
    Optionally normalize GO predictions on the full label set (if GO task and `normalize_go=True`),
    filter out columns with fewer than `min_positives` positive examples exclusively for metric
    computation, and compute the 6 official PDDB 2 metrics + Overall Score.
    """
    if (
        normalize_go
        and not is_deeploc
        and parents_dict is not None
        and children_dict is not None
        and go_sortings_ont is not None
    ):
        y_pred_eval = calc_normalized_y_pred(
            y_pred, labels, parents_dict, children_dict, go_sortings_ont
        )
    else:
        y_pred_eval = y_pred

    pos_counts = np.sum(y_eval_cafa >= 1.0, axis=0)
    valid_col_mask = pos_counts >= min_positives
    n_total = len(labels)
    n_valid = int(np.sum(valid_col_mask))
    excluded_labels = [lbl for lbl, keep in zip(labels, valid_col_mask.tolist()) if not keep]

    if n_valid == 0:
        max_pos = int(np.max(pos_counts)) if n_total else 0
        return {
            "OWA MCC": None,
            "OWA AUPRC": None,
            "OWA Fmax": None,
            "CWA MCC": None,
            "CWA AUPRC": None,
            "CWA Fmax": None,
            "OWA Score": None,
            "CWA Score": None,
            "Overall Score": None,
            "n_total_columns": n_total,
            "n_evaluated_columns": 0,
            "n_excluded_columns": n_total,
            "excluded_columns": excluded_labels,
            "warning": f"Zero target columns met min_positives={min_positives} (max column positives={max_pos}).",
        }

    raw_stats = run_statistics(
        y_pred_eval[:, valid_col_mask],
        y_eval_cafa[:, valid_col_mask],
        y_eval_owa[:, valid_col_mask],
        weights[valid_col_mask],
    )
    overall_score = float(get_sorting_score(raw_stats))

    owa_mcc = float(raw_stats["OWA Weighted MCC"])
    owa_auprc = float(raw_stats["OWA Weighted AUPRC"])
    owa_fmax = float(raw_stats["OWA Fmax (Inverse-Weighted)"])
    cwa_mcc = float(raw_stats["CAFA Weighted MCC"])
    cwa_auprc = float(raw_stats["CAFA AUPRC"])
    cwa_fmax = float(raw_stats["CAFA Weighted Fmax"])

    # If OWA AUPRC returned NaN (e.g. if zero columns had explicit negative 0.0 in OWA slice), recompute overall safely
    finite_vals = [v for v in [owa_mcc, owa_auprc, owa_fmax, cwa_mcc, cwa_auprc, cwa_fmax] if not np.isnan(v)]
    if np.isnan(overall_score) and finite_vals:
        overall_score = float(np.mean(finite_vals))

    owa_vals = [v for v in [owa_mcc, owa_auprc, owa_fmax] if not np.isnan(v)]
    cwa_vals = [v for v in [cwa_mcc, cwa_auprc, cwa_fmax] if not np.isnan(v)]

    return {
        "OWA MCC": round(owa_mcc, 6) if not np.isnan(owa_mcc) else None,
        "OWA AUPRC": round(owa_auprc, 6) if not np.isnan(owa_auprc) else None,
        "OWA Fmax": round(owa_fmax, 6) if not np.isnan(owa_fmax) else None,
        "CWA MCC": round(cwa_mcc, 6) if not np.isnan(cwa_mcc) else None,
        "CWA AUPRC": round(cwa_auprc, 6) if not np.isnan(cwa_auprc) else None,
        "CWA Fmax": round(cwa_fmax, 6) if not np.isnan(cwa_fmax) else None,
        "OWA Score": round(float(np.mean(owa_vals)), 6) if owa_vals else None,
        "CWA Score": round(float(np.mean(cwa_vals)), 6) if cwa_vals else None,
        "Overall Score": round(overall_score, 6),
        "n_total_columns": n_total,
        "n_evaluated_columns": n_valid,
        "n_excluded_columns": n_total - n_valid,
        "excluded_columns": excluded_labels,
    }