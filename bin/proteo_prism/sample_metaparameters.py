
#'discrete_choice': use choice method to sample from the list
#   these don't have the "expanded range" effect applied in the second round of optimization
#'int': use randint method to sample from the range
#   "expanded range" effect is applied here, but rounded later
#'float': use uniform method to sample from the range
#   "expanded range" effect is applied here (rounded to have at most 3 decimal places)

base_hyperparameter_space = {
    "ranges": {
        "max_depth": [4, 9],
        "min_data_in_leaf": [1, 50],
        "min_gain_to_split": [0.1, 4.0],
        "max_bin": [64, 96, 128, 192, 255, 255],
        # Regularização e Otimização
        "lr_exponent": [1,4],
        "lr_base": [1, 9], #lr = lr_base * (10 ** (-lr_exponent))
        "lambda_l2": [0.5, 1, 3, 6, 12, 24, 48, 72, 96, 128, 152],
        #"use_hess": [True],
        "gd_steps": [1, 2],
        # Amostragem (Controle de Overfitting)
        "colsample": [0.025, 0.8],
        "subsample": [0.2, 0.95],
        # Controle de Treinamento
        "ntrees": [4000, 32000],
        "es": [80, 300],
        "Random Falses Min Perc": [0.15, 0.29]
    },
    "types": {
        "max_depth": "int",
        "min_data_in_leaf": "int",
        "min_gain_to_split": "float",
        "max_bin": "discrete_choice",
        "lr_exponent": "int",
        "lr_base": "int",
        "lambda_l2": "discrete_choice",
        "gd_steps": "discrete_choice",
        "colsample": "float",
        "subsample": "float",
        "ntrees": "int",
        "es": "int",  
        "Random Falses Min Perc": "float"  
    }
}

# Physical validity bounds applied after +/-10% expansion in Round 2 so Py-Boost & RNS never receive out-of-domain values.
HARD_PARAM_BOUNDS: dict[str, tuple[float | int, float | int]] = {
    "max_depth": (2, 16),
    "min_data_in_leaf": (1, 500),
    "min_gain_to_split": (0.0, 20.0),
    "lr_exponent": (1, 5),
    "lr_base": (1, 9),
    "colsample": (0.01, 1.0),
    "subsample": (0.05, 1.0),
    "ntrees": (500, 60000),
    "es": (20, 1000),
    "Random Falses Min Perc": (0.01, 0.90),
}

GBDT_PARAM_KEYS: tuple[str, ...] = (
    "max_depth",
    "min_data_in_leaf",
    "min_gain_to_split",
    "max_bin",
    "lr",
    "lambda_l2",
    "gd_steps",
    "colsample",
    "subsample",
    "ntrees",
    "es",
    "use_hess",
)


def compute_lr_from_components(lr_base: int | float, lr_exponent: int | float) -> float:
    """Compute `lr = lr_base * (10 ** (-lr_exponent))` without floating-point representation drift."""
    return round(float(lr_base) * (10.0 ** (-int(round(lr_exponent)))), 6)


def normalize_sampled_config(raw_cfg: dict) -> dict:
    """Return a clean, JSON-serializable hyperparameter dict with derived `lr` and `use_hess`."""
    out: dict = {}
    types_map = base_hyperparameter_space["types"]
    for k, ptype in types_map.items():
        if k not in raw_cfg:
            continue
        val = raw_cfg[k]
        if ptype == "int":
            out[k] = int(round(float(val)))
        elif ptype == "float":
            out[k] = round(float(val), 3)
        elif ptype == "discrete_choice":
            fval = float(val)
            out[k] = int(fval) if fval.is_integer() and isinstance(val, (int, bool)) else (
                int(fval) if k in ("max_bin", "gd_steps") else fval
            )
    if "lr_base" in out and "lr_exponent" in out:
        out["lr"] = compute_lr_from_components(out["lr_base"], out["lr_exponent"])
    elif "lr" in raw_cfg:
        out["lr"] = round(float(raw_cfg["lr"]), 6)
    out["use_hess"] = bool(raw_cfg.get("use_hess", True))
    return out


def config_dedup_key(cfg: dict, is_deeploc: bool = False) -> str:
    """
    Build a deterministic canonical JSON signature for deduplicating parameter combinations
    on a given cluster (`Random Falses Min Perc` is omitted for DeepLoc where RNS is not used).
    """
    import json

    norm = normalize_sampled_config(cfg)
    eff: dict[str, int | float | bool] = {
        "max_depth": int(norm["max_depth"]),
        "min_data_in_leaf": int(norm["min_data_in_leaf"]),
        "min_gain_to_split": round(float(norm["min_gain_to_split"]), 3),
        "max_bin": int(norm["max_bin"]),
        "lr": round(float(norm["lr"]), 6),
        "lambda_l2": float(norm["lambda_l2"]),
        "gd_steps": int(norm["gd_steps"]),
        "colsample": round(float(norm["colsample"]), 3),
        "subsample": round(float(norm["subsample"]), 3),
        "ntrees": int(norm["ntrees"]),
        "es": int(norm["es"]),
        "use_hess": bool(norm.get("use_hess", True)),
    }
    if not is_deeploc and "Random Falses Min Perc" in norm:
        eff["Random Falses Min Perc"] = round(float(norm["Random Falses Min Perc"]), 3)
    return json.dumps(eff, sort_keys=True, separators=(",", ":"))


def extract_gbdt_and_soft_cfg(
    sampled_cfg: dict,
    base_soft_cfg: dict | None,
    is_deeploc: bool = False,
) -> tuple[dict, dict | None]:
    """
    Split a sampled hyperparameter dictionary into:
      1. `gbdt_params` ready for `train_fold_gbdt(...)`
      2. `soft_cfg` with updated `"Random Falses Min Perc"` for GO tasks (`None` for DeepLoc).
    """
    norm = normalize_sampled_config(sampled_cfg)
    gbdt_params = {k: norm[k] for k in GBDT_PARAM_KEYS if k in norm}
    gbdt_params.setdefault("use_hess", True)

    if is_deeploc or base_soft_cfg is None:
        return gbdt_params, None

    soft_out = dict(base_soft_cfg)
    if "Random Falses Min Perc" in norm:
        soft_out["Random Falses Min Perc"] = round(float(norm["Random Falses Min Perc"]), 3)
    return gbdt_params, soft_out


def sample_one_config(space: dict, rng) -> dict:
    """Sample a single hyperparameter configuration from `space` using a NumPy Generator `rng`."""
    ranges = space["ranges"]
    types = space["types"]
    raw: dict = {}
    for param, ptype in types.items():
        spec = ranges[param]
        if ptype == "discrete_choice":
            chosen = rng.choice(spec)
            raw[param] = chosen.item() if hasattr(chosen, "item") else chosen
        elif ptype == "int":
            low, high = int(round(spec[0])), int(round(spec[1]))
            if high < low:
                low, high = high, low
            raw[param] = int(rng.integers(low, high + 1))
        elif ptype == "float":
            low, high = float(spec[0]), float(spec[1])
            if high < low:
                low, high = high, low
            val = float(rng.uniform(low, high)) if high > low else low
            raw[param] = round(val, 3)
        else:
            raise ValueError(f"Unsupported hyperparameter type '{ptype}' for '{param}'.")
    return normalize_sampled_config(raw)


def sample_hyperparameter_configs(
    n_configs: int,
    space: dict | None = None,
    seed: int = 1337,
    is_deeploc: bool = False,
    exclude_keys: set[str] | None = None,
    id_prefix: str = "r1_cfg",
    max_attempts_multiplier: int = 50,
) -> list[dict]:
    """
    Deterministically sample up to `n_configs` distinct hyperparameter configurations
    from `space` (defaulting to `base_hyperparameter_space`).
    """
    import copy
    import numpy as np

    if n_configs <= 0:
        return []
    active_space = copy.deepcopy(space if space is not None else base_hyperparameter_space)
    rng = np.random.default_rng(int(seed))
    seen: set[str] = set(exclude_keys or set())
    configs: list[dict] = []
    max_attempts = max(100, int(n_configs) * int(max_attempts_multiplier))

    attempts = 0
    while len(configs) < n_configs and attempts < max_attempts:
        attempts += 1
        cand = sample_one_config(active_space, rng)
        dkey = config_dedup_key(cand, is_deeploc=is_deeploc)
        if dkey in seen:
            continue
        seen.add(dkey)
        idx = len(configs)
        cand_with_id = {
            "config_id": f"{id_prefix}_{idx:03d}",
            **cand,
        }
        configs.append(cand_with_id)

    # Fallback if discrete/collapsed space exhausted unique combinations before n_configs
    while len(configs) < n_configs:
        cand = sample_one_config(active_space, rng)
        idx = len(configs)
        configs.append({"config_id": f"{id_prefix}_{idx:03d}", **cand})

    return configs


def compute_high_performance_space(
    scored_configs: list[tuple[dict, float]],
    base_space: dict | None = None,
    top_fraction: float = 0.20,
    expand_fraction: float = 0.10,
) -> tuple[dict, dict]:
    """
    Compute Round 2 high-performance hyperparameter ranges for ONE task:
      1. Select top `ceil(len(scored_configs) * top_fraction)` combinations by validation score.
      2. For each parameter:
         - `'discrete_choice'`: keep choices from `base_space` within `[min_val, max_val]`
           observed in top configs (NO +/-10% expansion, per specification).
         - `'int'`: find `[min_val, max_val]`, expand by `+/- 10% * (max_val - min_val)`,
           round to integer, and clamp to `HARD_PARAM_BOUNDS`.
         - `'float'`: find `[min_val, max_val]`, expand by `+/- 10% * (max_val - min_val)`,
           round to at most 3 decimal places, and clamp to `HARD_PARAM_BOUNDS`.
      Returns `(refined_space, summary_diagnostics)`.
    """
    import copy
    import math

    if not scored_configs:
        raise ValueError("Cannot compute high-performance space from empty scored_configs.")

    ref_space = copy.deepcopy(base_space if base_space is not None else base_hyperparameter_space)
    valid_scored = [
        (normalize_sampled_config(cfg), float(score))
        for cfg, score in scored_configs
        if score is not None and not math.isnan(float(score))
    ]
    if not valid_scored:
        raise ValueError("No finite validation scores available to compute high-performance space.")

    valid_scored.sort(key=lambda item: item[1], reverse=True)
    n_total = len(valid_scored)
    n_top = max(1, min(n_total, int(math.ceil(n_total * float(top_fraction)))))
    top_entries = valid_scored[:n_top]
    top_cfgs = [c for c, _ in top_entries]

    new_ranges: dict[str, list] = {}
    param_diagnostics: dict[str, dict] = {}

    for param, ptype in ref_space["types"].items():
        orig_spec = list(ref_space["ranges"][param])
        vals = [c[param] for c in top_cfgs if param in c]
        if not vals:
            new_ranges[param] = orig_spec
            continue

        min_v = min(vals)
        max_v = max(vals)
        dist = float(max_v) - float(min_v)

        if ptype == "discrete_choice":
            # Discrete choices do NOT receive the +/-10% expanded range effect
            filtered = [v for v in orig_spec if float(min_v) - 1e-9 <= float(v) <= float(max_v) + 1e-9]
            new_ranges[param] = filtered if filtered else orig_spec
            param_diagnostics[param] = {
                "type": ptype,
                "top_min": min_v,
                "top_max": max_v,
                "refined_choices": new_ranges[param],
            }
        elif ptype == "int":
            raw_low = float(min_v) - float(expand_fraction) * dist
            raw_high = float(max_v) + float(expand_fraction) * dist
            low_i = int(round(raw_low))
            high_i = int(round(raw_high))
            if param in HARD_PARAM_BOUNDS:
                b_lo, b_hi = HARD_PARAM_BOUNDS[param]
                low_i = max(int(b_lo), min(int(b_hi), low_i))
                high_i = max(int(b_lo), min(int(b_hi), high_i))
            if high_i < low_i:
                low_i, high_i = high_i, low_i
            new_ranges[param] = [low_i, high_i]
            param_diagnostics[param] = {
                "type": ptype,
                "top_min": int(min_v),
                "top_max": int(max_v),
                "distance": int(max_v) - int(min_v),
                "refined_range": [low_i, high_i],
            }
        elif ptype == "float":
            raw_low = float(min_v) - float(expand_fraction) * dist
            raw_high = float(max_v) + float(expand_fraction) * dist
            low_f = round(raw_low, 3)
            high_f = round(raw_high, 3)
            if param in HARD_PARAM_BOUNDS:
                b_lo, b_hi = HARD_PARAM_BOUNDS[param]
                low_f = round(max(float(b_lo), min(float(b_hi), low_f)), 3)
                high_f = round(max(float(b_lo), min(float(b_hi), high_f)), 3)
            if high_f < low_f:
                low_f, high_f = high_f, low_f
            new_ranges[param] = [low_f, high_f]
            param_diagnostics[param] = {
                "type": ptype,
                "top_min": round(float(min_v), 3),
                "top_max": round(float(max_v), 3),
                "distance": round(dist, 3),
                "refined_range": [low_f, high_f],
            }

    refined_space = {
        "ranges": new_ranges,
        "types": dict(ref_space["types"]),
    }
    diagnostics = {
        "n_total_evaluated": n_total,
        "n_top_selected": n_top,
        "top_fraction": top_fraction,
        "expand_fraction": expand_fraction,
        "top_score_max": round(float(top_entries[0][1]), 6),
        "top_score_min": round(float(top_entries[-1][1]), 6),
        "top_config_ids": [c.get("config_id") for c, _ in top_entries],
        "parameters": param_diagnostics,
    }
    return refined_space, diagnostics
