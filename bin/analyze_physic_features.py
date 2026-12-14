"""
Comparative impact analysis of Physicochemical Sequence Features (Core-6 x 5 bins and
Core-8 x 4 bins) vs. the exact same 24-48 (MF + BP + CC, interpro + taxid) baseline.

Because all three experiments share the EXACT same clustering (`clustering-40-24-48`)
and exact same 19 representative clusters (4 MF, 12 BP, 3 CC), every comparison is
100% paired across:
  1. Ontology (`MF`, `BP`, `CC`) — both cluster-level and per-GO-term (OOF & Test)
  2. Information Accretion (`Low IA` vs `High IA`, split at ontology median & quartiles)
  3. Swiss-Prot Frequency (`Low Freq` vs `High Freq`, split at ontology median & quartiles)

Writes:
  - outputs/reports/physic_features_impact_24_48.md
  - outputs/reports/physic_features_impact_24_48.json
  - outputs/reports/physic_features_figures/physic_impact_by_ontology_ia_freq.png

Usage:
    ./env/bin/python bin/analyze_physic_features.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR / "bin") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "bin"))

from proteo_prism.per_term_evaluation import (  # noqa: E402
    load_or_compute_experiment_per_term_metrics,
)
from proteo_prism.speed_analysis import inspect_experiment_metadata  # noqa: E402


def _discover_deeploc_experiments(experiments_dir: Path) -> list[tuple[str, str, Path]]:
    """
    Find latest DEEPLOC-only experiments for each feature ablation variant:
      1. plm_only: ()
      2. interpro_taxid: ('interpro', 'taxid')
      3. interpro_taxid_core6: ('interpro', 'taxid', 'physic_core6_5bins')
      4. interpro_taxid_core8: ('interpro', 'taxid', 'physic_core8_4bins')
      5. plm_core6 (optional): ('physic_core6_5bins',)
      6. plm_core8 (optional): ('physic_core8_4bins',)
    """
    variants = [
        ("plm_only", "PLM Embeddings Only", ()),
        ("plm_core6", "PLM + Core-6 × 5 bins", ("physic_core6_5bins",)),
        ("plm_core8", "PLM + Core-8 × 4 bins", ("physic_core8_4bins",)),
        ("interpro_taxid", "PLM + InterPro + TaxID", ("interpro", "taxid")),
        ("interpro_taxid_core6", "PLM + InterPro + TaxID + Core-6 × 5 bins", ("interpro", "taxid", "physic_core6_5bins")),
        ("interpro_taxid_core8", "PLM + InterPro + TaxID + Core-8 × 4 bins", ("interpro", "taxid", "physic_core8_4bins")),
    ]
    found: dict[str, Path] = {}
    for exp_dir in sorted(p for p in experiments_dir.iterdir() if p.is_dir()):
        meta = inspect_experiment_metadata(exp_dir)
        if not meta:
            continue
        tasks = {t.upper() for t in (meta.get("tasks_trained") or [])}
        if tasks != {"DEEPLOC"}:
            continue
        ef = tuple(meta.get("extra_features") or [])
        for v_key, _, expected_ef in variants:
            if ef == expected_ef:
                prev = found.get(v_key)
                if prev is None or (exp_dir / "stats.json").exists() or not (prev / "stats.json").exists():
                    found[v_key] = exp_dir

    return [(vk, vlbl, found[vk]) for vk, vlbl, _ in variants if vk in found]


def _extract_deeploc_summary(exp_dir: Path, label: str) -> dict[str, Any] | None:
    stats_path = exp_dir / "stats.json"
    if not stats_path.exists():
        return None
    st = json.loads(stats_path.read_text(encoding="utf-8"))
    t = st.get("statistics", {}).get("tasks", {}).get("DEEPLOC")
    if not t:
        return None
    cfg = st.get("configs_used", {}).get("DEEPLOC", {})
    folds = t.get("cv_folds") or []
    return {
        "label": label,
        "experiment_name": exp_dir.name,
        "extra_features": st.get("extra_features", []),
        "feature_dim": cfg.get("feature_dim"),
        "poolings": cfg.get("poolings", []),
        "fit_time_sec": round(sum(float(f.get("fit_time_sec", 0.0)) for f in folds), 2),
        "mean_trees": round(float(np.mean([f.get("best_trees", 0) for f in folds])), 1) if folds else 0.0,
        "oof": t.get("oof_validation_combined") or {},
        "test": t.get("test_ensemble") or {},
    }


def _plot_deeploc_ablation(dl_records: list[dict[str, Any]], out_path: Path) -> None:
    """Plot DeepLoc OOF Validation and Time-Split Test scores across feature configurations."""
    if not dl_records:
        return

    short_names = []
    for r in dl_records:
        ef = tuple(r["extra_features"])
        if ef == ():
            short_names.append("PLM Only\n(1,920d)")
        elif ef == ("physic_core6_5bins",):
            short_names.append("PLM + Core6×5\n(1,926d)")
        elif ef == ("physic_core8_4bins",):
            short_names.append("PLM + Core8×4\n(1,928d)")
        elif ef == ("interpro", "taxid"):
            short_names.append("PLM + InterPro\n+ TaxID (1,984d)")
        elif ef == ("interpro", "taxid", "physic_core6_5bins"):
            short_names.append("PLM + IP + Tax\n+ Core6×5 (1,990d)")
        elif ef == ("interpro", "taxid", "physic_core8_4bins"):
            short_names.append("PLM + IP + Tax\n+ Core8×4 (1,992d)")
        else:
            short_names.append(r["label"])

    x = np.arange(len(dl_records))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=150)

    for ax, split_key, title in (
        (ax1, "oof", "DEEPLOC — OOF Validation"),
        (ax2, "test", "DEEPLOC — Time-Split Test Ensemble"),
    ):
        owa = [100.0 * float(r[split_key].get("OWA Score", 0.0)) for r in dl_records]
        cwa = [100.0 * float(r[split_key].get("CWA Score", 0.0)) for r in dl_records]
        ov = [100.0 * float(r[split_key].get("Overall Score", 0.0)) for r in dl_records]

        b1 = ax.bar(x - w, owa, w, label="OWA Score (%)", color="#16a34a", alpha=0.88)
        b2 = ax.bar(x, cwa, w, label="CWA Score (%)", color="#dc2626", alpha=0.88)
        b3 = ax.bar(x + w, ov, w, label="Overall Score (%)", color="#2563eb", alpha=0.92)

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.3,
                    fontweight="bold",
                )

        all_v = owa + cwa + ov
        ymin = max(0.0, min(all_v) - 4.5)
        ymax = min(100.0, max(all_v) + 7.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.4, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=9.8)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", ncol=3, frameon=True, fontsize=7.8)

    fig.suptitle(
        "DEEPLOC Feature Ablation: PLM vs. InterPro+TaxID vs. Physicochemical Features",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _discover_24_48_physic_experiments(experiments_dir: Path) -> dict[str, Path]:
    """Find latest completed (or in-progress) 24-48 MF+BP+CC runs for baseline, core6, core8."""
    targets = {
        "baseline": ("interpro", "taxid"),
        "core6_5bins": ("interpro", "taxid", "physic_core6_5bins"),
        "core8_4bins": ("interpro", "taxid", "physic_core8_4bins"),
    }
    found: dict[str, Path] = {}
    for exp_dir in sorted(p for p in experiments_dir.iterdir() if p.is_dir()):
        meta = inspect_experiment_metadata(exp_dir)
        if not meta:
            continue
        if meta.get("clustering_name") != "clustering-40-24-48":
            continue
        tasks = {t.upper() for t in (meta.get("tasks_trained") or [])}
        if not {"MF", "BP", "CC"}.issubset(tasks):
            continue
        ef = tuple(meta.get("extra_features") or [])
        for key, expected_ef in targets.items():
            if ef == expected_ef:
                prev = found.get(key)
                if prev is None or (exp_dir / "stats.json").exists() or not (prev / "stats.json").exists():
                    found[key] = exp_dir
    return found


def _load_cluster_metrics(exp_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-cluster OOF & Test metrics + cluster metadata (ia_mean, freq_mean)."""
    stats_path = exp_dir / "stats.json"
    out: dict[str, dict[str, Any]] = {}
    if stats_path.exists():
        st = json.loads(stats_path.read_text(encoding="utf-8"))
        for tk, tv in st.get("statistics", {}).get("tasks", {}).items():
            ont = str(tv.get("base_ontology") or tk.split(":")[0]).upper()
            if ont not in ("MF", "BP", "CC"):
                continue
            cid = str(tv.get("cluster_id") or tk.split(":")[-1])
            cm = tv.get("cluster_metadata") or {}
            out[cid] = {
                "ontology": ont,
                "cluster_id": cid,
                "n_targets": int(tv.get("n_targets", 0)),
                "ia_mean": cm.get("ia_mean"),
                "freq_mean": cm.get("freq_mean"),
                "oof": tv.get("oof_validation_combined") or {},
                "test": tv.get("test_ensemble") or {},
            }
    else:
        inc_path = exp_dir / "validation_metrics_incremental.json"
        if inc_path.exists():
            inc = json.loads(inc_path.read_text(encoding="utf-8"))
            for tk, tv in inc.items():
                ont = tk.split(":")[0].upper()
                if ont not in ("MF", "BP", "CC"):
                    continue
                if "oof_validation_main" not in tv:
                    continue
                cid = str(tv.get("cluster_id") or tk.split(":")[-1])
                out[cid] = {
                    "ontology": ont,
                    "cluster_id": cid,
                    "n_targets": int(tv["oof_validation_main"].get("n_total_columns", 0)),
                    "ia_mean": None,
                    "freq_mean": None,
                    "oof": tv["oof_validation_main"],
                    "test": {},
                }
    return out


def _paired_delta_stats(
    base_vals: list[float],
    cand_vals: list[float],
) -> dict[str, Any] | None:
    if not base_vals:
        return None
    diffs = [100.0 * (c - b) for b, c in zip(base_vals, cand_vals)]
    return {
        "n": len(diffs),
        "base_mean_pct": round(100.0 * float(np.mean(base_vals)), 3),
        "cand_mean_pct": round(100.0 * float(np.mean(cand_vals)), 3),
        "delta_pp": round(float(np.mean(diffs)), 3),
        "median_delta_pp": round(float(np.median(diffs)), 3),
        "wins": int(sum(1 for d in diffs if d > 0)),
    }


def _summarize_cluster_deltas(
    base_cl: dict[str, dict[str, Any]],
    cand_cl: dict[str, dict[str, Any]],
    split_key: str = "oof",
) -> dict[str, Any]:
    common = sorted(c for c in cand_cl if c in base_cl)
    by_ont: dict[str, Any] = {}
    for ont in ("MF", "BP", "CC", "ALL"):
        cids = common if ont == "ALL" else [c for c in common if base_cl[c]["ontology"] == ont]
        if not cids:
            continue
        row: dict[str, Any] = {"n_clusters": len(cids)}
        for m_short, m_key in (("owa", "OWA Score"), ("cwa", "CWA Score"), ("overall", "Overall Score")):
            bv, cv = [], []
            for cid in cids:
                sb = base_cl[cid].get(split_key, {}).get(m_key)
                sc = cand_cl[cid].get(split_key, {}).get(m_key)
                if sb is not None and sc is not None and math.isfinite(sb) and math.isfinite(sc):
                    bv.append(float(sb))
                    cv.append(float(sc))
            row[m_short] = _paired_delta_stats(bv, cv)
        by_ont[ont] = row
    return by_ont


def _summarize_per_term_stratified(
    base_pt: dict[str, Any],
    cand_pt: dict[str, Any],
    split_key: str = "oof",
) -> dict[str, Any]:
    """
    Compare per-GO-term paired deltas stratified by:
      - Ontology (MF, BP, CC, ALL)
      - IA bucket (Low IA <= median vs High IA > median, within each ontology)
      - Freq bucket (Low Freq <= median vs High Freq > median, within each ontology)
    """
    records: list[dict[str, Any]] = []
    for ont in ("MF", "BP", "CC"):
        bm = base_pt.get("ontologies", {}).get(ont, {})
        cm = cand_pt.get("ontologies", {}).get(ont, {})
        common_terms = sorted(t for t in cm if t in bm)
        if not common_terms:
            continue

        ias = [float(bm[t]["ia_weight"]) for t in common_terms]
        freqs = [int((bm[t].get("oof") or {}).get("n_cwa_pos", 0)) for t in common_terms]
        ia_med = float(np.median(ias))
        freq_med = float(np.median(freqs))

        for t in common_terms:
            b_sub = bm[t].get(split_key) or {}
            c_sub = cm[t].get(split_key) or {}
            ia_v = float(bm[t]["ia_weight"])
            fr_v = int((bm[t].get("oof") or {}).get("n_cwa_pos", 0))
            records.append(
                {
                    "ontology": ont,
                    "term": t,
                    "ia": ia_v,
                    "freq": fr_v,
                    "ia_bin": "High IA" if ia_v > ia_med else "Low IA",
                    "freq_bin": "High Freq" if fr_v > freq_med else "Low Freq",
                    "b_owa": b_sub.get("OWA Score"),
                    "c_owa": c_sub.get("OWA Score"),
                    "b_cwa": b_sub.get("CWA Score"),
                    "c_cwa": c_sub.get("CWA Score"),
                    "b_overall": b_sub.get("Overall Score"),
                    "c_overall": c_sub.get("Overall Score"),
                }
            )

    def _agg(sub_recs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_terms": len(sub_recs)}
        for m in ("owa", "cwa", "overall"):
            bv, cv = [], []
            for r in sub_recs:
                if r[f"b_{m}"] is not None and r[f"c_{m}"] is not None:
                    bv.append(float(r[f"b_{m}"]))
                    cv.append(float(r[f"c_{m}"]))
            out[m] = _paired_delta_stats(bv, cv)
        return out

    result: dict[str, Any] = {
        "by_ontology": {},
        "by_ia": {},
        "by_freq": {},
        "by_ont_ia": {},
        "by_ont_freq": {},
    }
    for ont in ("MF", "BP", "CC", "ALL"):
        sub = records if ont == "ALL" else [r for r in records if r["ontology"] == ont]
        if sub:
            result["by_ontology"][ont] = _agg(sub)

    for b in ("Low IA", "High IA"):
        sub = [r for r in records if r["ia_bin"] == b]
        if sub:
            result["by_ia"][b] = _agg(sub)
        for ont in ("MF", "BP", "CC"):
            sub_o = [r for r in sub if r["ontology"] == ont]
            if sub_o:
                result["by_ont_ia"][f"{ont} | {b}"] = _agg(sub_o)

    for b in ("Low Freq", "High Freq"):
        sub = [r for r in records if r["freq_bin"] == b]
        if sub:
            result["by_freq"][b] = _agg(sub)
        for ont in ("MF", "BP", "CC"):
            sub_o = [r for r in sub if r["ontology"] == ont]
            if sub_o:
                result["by_ont_freq"][f"{ont} | {b}"] = _agg(sub_o)

    return result


def _plot_physic_impact(
    comparisons: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot paired deltas (p.p.) vs Baseline by Ontology, High/Low IA, and High/Low Freq."""
    cands = [k for k in ("core6_5bins", "core8_4bins") if k in comparisons]
    if not cands:
        return

    cand_labels = {
        "core6_5bins": "+ Core-6 × 5 bins (6 dims)",
        "core8_4bins": "+ Core-8 × 4 bins (8 dims)",
    }
    cand_colors = {"core6_5bins": "#2563eb", "core8_4bins": "#10b981"}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    # Panel 1: By Ontology (Cluster OOF Overall & Test Overall deltas)
    ax1 = axes[0]
    onts = ["MF", "BP", "CC", "ALL"]
    x1 = np.arange(len(onts))
    w = 0.34
    for i, ck in enumerate(cands):
        offset = (-w / 2 if i == 0 else w / 2) if len(cands) == 2 else 0.0
        vals = [
            (comparisons[ck]["cluster_oof"].get(o, {}).get("overall") or {}).get("delta_pp", 0.0)
            for o in onts
        ]
        bars = ax1.bar(x1 + offset, vals, w, label=cand_labels[ck], color=cand_colors[ck], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax1.annotate(
                f"{v:+.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 4 if v >= 0 else -11),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
            )
    ax1.axhline(0.0, color="#374151", linewidth=1.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(onts, fontsize=9.5)
    ax1.set_ylabel("Δ OOF Overall vs. Baseline (p.p.)", fontsize=9.5)
    ax1.set_title("Impact by Ontology (Cluster OOF Overall)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="best", frameon=True, fontsize=8.0)

    # Panel 2: By IA (Per-Term OOF CWA deltas)
    ax2 = axes[1]
    ia_keys = ["MF | Low IA", "MF | High IA", "BP | Low IA", "BP | High IA", "CC | Low IA", "CC | High IA"]
    x2 = np.arange(len(ia_keys))
    for i, ck in enumerate(cands):
        offset = (-w / 2 if i == 0 else w / 2) if len(cands) == 2 else 0.0
        vals = [
            (comparisons[ck]["per_term_oof"]["by_ont_ia"].get(k, {}).get("cwa") or {}).get("delta_pp", 0.0)
            for k in ia_keys
        ]
        bars = ax2.bar(x2 + offset, vals, w, label=cand_labels[ck], color=cand_colors[ck], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax2.annotate(
                f"{v:+.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 4 if v >= 0 else -11),
                textcoords="offset points",
                ha="center",
                fontsize=7.0,
                fontweight="bold",
            )
    ax2.axhline(0.0, color="#374151", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([k.replace(" | ", "\n") for k in ia_keys], fontsize=8.2)
    ax2.set_ylabel("Δ Per-Term OOF CWA vs. Baseline (p.p.)", fontsize=9.5)
    ax2.set_title("Impact by Information Accretion (Low vs High IA)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: By Frequency (Per-Term OOF CWA deltas)
    ax3 = axes[2]
    fr_keys = ["MF | Low Freq", "MF | High Freq", "BP | Low Freq", "BP | High Freq", "CC | Low Freq", "CC | High Freq"]
    x3 = np.arange(len(fr_keys))
    for i, ck in enumerate(cands):
        offset = (-w / 2 if i == 0 else w / 2) if len(cands) == 2 else 0.0
        vals = [
            (comparisons[ck]["per_term_oof"]["by_ont_freq"].get(k, {}).get("cwa") or {}).get("delta_pp", 0.0)
            for k in fr_keys
        ]
        bars = ax3.bar(x3 + offset, vals, w, label=cand_labels[ck], color=cand_colors[ck], alpha=0.88)
        for bar, v in zip(bars, vals):
            ax3.annotate(
                f"{v:+.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 4 if v >= 0 else -11),
                textcoords="offset points",
                ha="center",
                fontsize=7.0,
                fontweight="bold",
            )
    ax3.axhline(0.0, color="#374151", linewidth=1.0)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([k.replace(" | ", "\n") for k in fr_keys], fontsize=8.2)
    ax3.set_ylabel("Δ Per-Term OOF CWA vs. Baseline (p.p.)", fontsize=9.5)
    ax3.set_title("Impact by Swiss-Prot Frequency (Low vs High Freq)", fontsize=10.8, fontweight="bold", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    for ax in axes:
        ymin, ymax = ax.get_ylim()
        pad = max(0.3, (ymax - ymin) * 0.18)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Physicochemical Features Impact (24-48 MF+BP+CC, Paired vs. InterPro+TaxID Baseline)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_test_overall_by_ontology(
    comparisons: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot paired Δ Time-Split Test Ensemble Overall Score (p.p.) vs Baseline by ontology only."""
    cands = [k for k in ("core6_5bins", "core8_4bins") if k in comparisons]
    if not cands:
        return

    cand_labels = {
        "core6_5bins": "+ Core-6 × 5 bins (6 dims)",
        "core8_4bins": "+ Core-8 × 4 bins (8 dims)",
    }
    cand_colors = {"core6_5bins": "#2563eb", "core8_4bins": "#10b981"}

    onts = ["MF", "BP", "CC", "ALL"]
    x = np.arange(len(onts))
    w = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)

    all_vals: list[float] = []
    for i, ck in enumerate(cands):
        offset = (-w / 2 if i == 0 else w / 2) if len(cands) == 2 else 0.0
        vals = []
        wins_txt = []
        for o in onts:
            st = (comparisons[ck]["cluster_test"].get(o) or {}).get("overall") or {}
            v = float(st.get("delta_pp", 0.0))
            vals.append(v)
            wins_txt.append(f"({st.get('wins', 0)}/{st.get('n', 0)})" if st else "")
        all_vals.extend(vals)
        bars = ax.bar(x + offset, vals, w, label=cand_labels[ck], color=cand_colors[ck], alpha=0.9)
        for bar, v, wt in zip(bars, vals, wins_txt):
            ax.annotate(
                f"{v:+.2f} pp\n{wt}",
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 5 if v >= 0 else -20),
                textcoords="offset points",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.axhline(0.0, color="#374151", linewidth=1.1)
    max_abs = max([abs(v) for v in all_vals] + [0.15])
    ax.set_ylim(-max_abs * 1.55, max_abs * 1.55)
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["MF\n(4 clusters)", "BP\n(12 clusters)", "CC\n(3 clusters)", "ALL\n(19 clusters)"],
        fontsize=9.8,
        fontweight="bold",
    )
    ax.set_ylabel("Δ Time-Split Test Overall Score vs. Baseline (p.p.)", fontsize=10.0)
    ax.set_title(
        "Physicochemical Features Impact — Time-Split Test Overall Score by Ontology\n"
        "(24-48 MF+BP+CC, Paired vs. InterPro+TaxID Baseline)",
        fontsize=11.2,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze impact of Core-6x5 and Core-8x4 physicochemical features.")
    parser.add_argument("--experiments-dir", type=Path, default=PROJECT_DIR / "outputs" / "experiments")
    parser.add_argument("--report-path", type=Path, default=PROJECT_DIR / "outputs" / "reports" / "physic_features_impact_24_48.md")
    parser.add_argument("--json-path", type=Path, default=PROJECT_DIR / "outputs" / "reports" / "physic_features_impact_24_48.json")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_DIR / "outputs" / "reports" / "physic_features_figures")
    args = parser.parse_args()

    found = _discover_24_48_physic_experiments(args.experiments_dir)
    if "baseline" not in found:
        raise FileNotFoundError("Baseline 24-48 MF+BP+CC (interpro+taxid) experiment not found.")

    base_dir = found["baseline"]
    base_cl = _load_cluster_metrics(base_dir)
    base_pt, go_res = load_or_compute_experiment_per_term_metrics(base_dir, PROJECT_DIR)

    comparisons: dict[str, dict[str, Any]] = {}
    for ck in ("core6_5bins", "core8_4bins"):
        if ck not in found:
            continue
        cdir = found[ck]
        c_cl = _load_cluster_metrics(cdir)
        c_pt, go_res = load_or_compute_experiment_per_term_metrics(cdir, PROJECT_DIR, go_resources=go_res)
        comparisons[ck] = {
            "experiment_name": cdir.name,
            "completed": (cdir / "stats.json").exists(),
            "cluster_oof": _summarize_cluster_deltas(base_cl, c_cl, "oof"),
            "cluster_test": _summarize_cluster_deltas(base_cl, c_cl, "test"),
            "per_term_oof": _summarize_per_term_stratified(base_pt, c_pt, "oof"),
            "per_term_test": _summarize_per_term_stratified(base_pt, c_pt, "test"),
        }

    # Discover & analyze DeepLoc feature ablation experiments
    dl_found = _discover_deeploc_experiments(args.experiments_dir)
    deeploc_ablation: list[dict[str, Any]] = []
    for vk, vlbl, ddir in dl_found:
        rec = _extract_deeploc_summary(ddir, vlbl)
        if rec is not None:
            rec["variant_key"] = vk
            deeploc_ablation.append(rec)

    fig_path = args.figures_dir / "physic_impact_by_ontology_ia_freq.png"
    fig_test_path = args.figures_dir / "physic_impact_test_overall_by_ontology.png"
    fig_dl_path = args.figures_dir / "physic_impact_deeploc_ablation.png"
    _plot_physic_impact(comparisons, fig_path)
    _plot_test_overall_by_ontology(comparisons, fig_test_path)
    if deeploc_ablation:
        _plot_deeploc_ablation(deeploc_ablation, fig_dl_path)

    # Build Markdown report
    lines = [
        "# Impacto das Features Físico-Químicas (`Core-6 × 5 bins` e `Core-8 × 4 bins`) — 24-48 (`MF + BP + CC`)",
        "",
        f"- **Gerado em:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Baseline (`interpro + taxid`):** `{base_dir.name}`",
    ]
    for ck, cdata in comparisons.items():
        lines.append(f"- **Candidato `{ck}`:** `{cdata['experiment_name']}` (`{'completed' if cdata['completed'] else 'in_progress'}`)")
    lines.append("")

    def _fmt_d(d: dict | None) -> str:
        if not d:
            return "—"
        return f"{d['base_mean_pct']:.2f}% -> {d['cand_mean_pct']:.2f}% (**{d['delta_pp']:+.2f} pp**, {d['wins']}/{d['n']})"

    for ck, cdata in comparisons.items():
        lines += [
            f"## 1. Comparação Pareada por Ontologia: Baseline vs. `{ck}`",
            "",
            "### 1.1. Nível de Cluster (OOF Validation & Time-Split Test)",
            "",
            "| Ontologia | Clusters | OOF OWA (`Δ`, vit.) | OOF CWA (`Δ`, vit.) | **OOF Overall (`Δ`, vit.)** | **Test Overall (`Δ`, vit.)** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ont in ("MF", "BP", "CC", "ALL"):
            co = cdata["cluster_oof"].get(ont)
            ct = cdata["cluster_test"].get(ont, {})
            if not co:
                continue
            lines.append(
                f"| **{ont}** | {co['n_clusters']} | {_fmt_d(co.get('owa'))} | "
                f"{_fmt_d(co.get('cwa'))} | {_fmt_d(co.get('overall'))} | {_fmt_d(ct.get('overall'))} |"
            )

        lines += [
            "",
            f"### 1.2. Estratificação por Information Accretion (IA Baixo vs. Alto — Per-Term OOF, `{ck}`)",
            "",
            "| Estrato | Termos | Per-Term OWA (`Δ`) | **Per-Term CWA (`Δ`)** | **Per-Term Overall (`Δ`)** | Test CWA (`Δ`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for key in ("Low IA", "High IA"):
            so = cdata["per_term_oof"]["by_ia"].get(key)
            st = cdata["per_term_test"]["by_ia"].get(key, {})
            if so:
                lines.append(
                    f"| **ALL \\| {key}** | {so['n_terms']} | {_fmt_d(so.get('owa'))} | "
                    f"{_fmt_d(so.get('cwa'))} | {_fmt_d(so.get('overall'))} | {_fmt_d(st.get('cwa'))} |"
                )
        for key in ("MF | Low IA", "MF | High IA", "BP | Low IA", "BP | High IA", "CC | Low IA", "CC | High IA"):
            so = cdata["per_term_oof"]["by_ont_ia"].get(key)
            st = cdata["per_term_test"]["by_ont_ia"].get(key, {})
            if so:
                lbl = key.replace(" | ", " — ")
                lines.append(
                    f"| {lbl} | {so['n_terms']} | {_fmt_d(so.get('owa'))} | "
                    f"{_fmt_d(so.get('cwa'))} | {_fmt_d(so.get('overall'))} | {_fmt_d(st.get('cwa'))} |"
                )

        lines += [
            "",
            f"### 1.3. Estratificação por Frequência no Swiss-Prot (Baixa vs. Alta — Per-Term OOF, `{ck}`)",
            "",
            "| Estrato | Termos | Per-Term OWA (`Δ`) | **Per-Term CWA (`Δ`)** | **Per-Term Overall (`Δ`)** | Test CWA (`Δ`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for key in ("Low Freq", "High Freq"):
            so = cdata["per_term_oof"]["by_freq"].get(key)
            st = cdata["per_term_test"]["by_freq"].get(key, {})
            if so:
                lines.append(
                    f"| **ALL \\| {key}** | {so['n_terms']} | {_fmt_d(so.get('owa'))} | "
                    f"{_fmt_d(so.get('cwa'))} | {_fmt_d(so.get('overall'))} | {_fmt_d(st.get('cwa'))} |"
                )
        for key in ("MF | Low Freq", "MF | High Freq", "BP | Low Freq", "BP | High Freq", "CC | Low Freq", "CC | High Freq"):
            so = cdata["per_term_oof"]["by_ont_freq"].get(key)
            st = cdata["per_term_test"]["by_ont_freq"].get(key, {})
            if so:
                lbl = key.replace(" | ", " — ")
                lines.append(
                    f"| {lbl} | {so['n_terms']} | {_fmt_d(so.get('owa'))} | "
                    f"{_fmt_d(so.get('cwa'))} | {_fmt_d(so.get('overall'))} | {_fmt_d(st.get('cwa'))} |"
                )
        lines.append("")

    if deeploc_ablation:
        base_dl = deeploc_ablation[0]
        ip_dl = next((r for r in deeploc_ablation if r["variant_key"] == "interpro_taxid"), base_dl)
        lines += [
            "## 2. Impacto Específico em DEEPLOC (Ablação Completa de Features)",
            "",
            "| Configuração DEEPLOC | Dimensão | Fit Total (2 splits) | Árvores Médias | OOF OWA | OOF CWA | **OOF Overall (`Δ vs PLM`, `Δ vs IP+Tax`)** | **Test Overall (`Δ vs PLM`, `Δ vs IP+Tax`)** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        b_oof = 100.0 * float(base_dl["oof"]["Overall Score"])
        b_tst = 100.0 * float(base_dl["test"]["Overall Score"])
        ip_oof = 100.0 * float(ip_dl["oof"]["Overall Score"])
        ip_tst = 100.0 * float(ip_dl["test"]["Overall Score"])
        for r in deeploc_ablation:
            ro_owa = 100.0 * float(r["oof"]["OWA Score"])
            ro_cwa = 100.0 * float(r["oof"]["CWA Score"])
            ro_ov = 100.0 * float(r["oof"]["Overall Score"])
            rt_ov = 100.0 * float(r["test"]["Overall Score"])
            lines.append(
                f"| **{r['label']}** | `{r['feature_dim']}` | {r['fit_time_sec']:.1f}s | {r['mean_trees']:.0f} | "
                f"{ro_owa:.2f}% | {ro_cwa:.2f}% | "
                f"**{ro_ov:.2f}%** (`{ro_ov - b_oof:+.2f} pp`, `{ro_ov - ip_oof:+.2f} pp`) | "
                f"**{rt_ov:.2f}%** (`{rt_ov - b_tst:+.2f} pp`, `{rt_ov - ip_tst:+.2f} pp`) |"
            )
        lines.append("")

    rel_fig = fig_path.relative_to(args.report_path.parent) if fig_path.is_relative_to(args.report_path.parent) else fig_path
    rel_fig_test = fig_test_path.relative_to(args.report_path.parent) if fig_test_path.is_relative_to(args.report_path.parent) else fig_test_path
    lines += [
        "## 3. Gráficos Comparativos",
        "",
        f"![Impacto no Overall Score de Teste por Ontologia]({rel_fig_test})",
        "",
        f"![Impacto das Features Físico-Químicas por Ontologia, IA e Frequência]({rel_fig})",
        "",
    ]
    if deeploc_ablation and fig_dl_path.exists():
        rel_fig_dl = fig_dl_path.relative_to(args.report_path.parent) if fig_dl_path.is_relative_to(args.report_path.parent) else fig_dl_path
        lines += [
            f"![Ablação de Features em DEEPLOC]({rel_fig_dl})",
            "",
        ]

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines), encoding="utf-8")
    args.json_path.write_text(
        json.dumps(
            {
                "baseline": base_dir.name,
                "comparisons": comparisons,
                "deeploc_ablation": deeploc_ablation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved Physicochemical Impact Report -> {args.report_path}")
    print(f"Saved Figure -> {fig_path}")
    for ck, cdata in comparisons.items():
        print(f"\n=== {ck} vs Baseline (Cluster OOF Overall) ===")
        for ont in ("MF", "BP", "CC", "ALL"):
            ov = (cdata["cluster_oof"].get(ont) or {}).get("overall")
            if ov:
                print(f"  {ont:<4}: {ov['base_mean_pct']:.2f}% -> {ov['cand_mean_pct']:.2f}% ({ov['delta_pp']:+.2f} pp, wins {ov['wins']}/{ov['n']})")


if __name__ == "__main__":
    main()

