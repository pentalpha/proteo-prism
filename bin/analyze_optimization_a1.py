"""
CLI for Optimization A1: Cluster Size vs. Training Speed, Quality, and Full-Training Projections.

Auto-discovers the latest Phase 1 MF+BP (interpro+taxid) experiments for the
target cluster-size ranges ([20,30], [50,60], [80,90], [120,130]) — supporting
both completed (`stats.json`) and in-progress (`validation_metrics_incremental.json`)
runs — and writes:
  - outputs/reports/optimization_a1_cluster_size_speed.md
  - outputs/reports/optimization_a1_cluster_size_speed.json
  - outputs/reports/optimization_a1_figures/*.png

Usage:
    ./env/bin/python bin/analyze_optimization_a1.py
    ./env/bin/python bin/analyze_optimization_a1.py --experiments exp1 exp2 ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR / "bin") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "bin"))

from proteo_prism.speed_analysis import (  # noqa: E402
    DEFAULT_A1_RANGES,
    fmt_duration,
    run_optimization_a1_analysis,
)


def _print_terminal_summary(summary: dict) -> None:
    regimes = summary["regimes"]
    missing = summary.get("missing_ranges", [])

    print("\n=== Otimização A1: Velocidade & Projeções (Termos/Cluster) ===")
    header = (
        f"{'Faixa':<9} {'Status':<11} {'Mod':>6} "
        f"{'MF t/s':>8} {'BP t/s':>8} {'All t/s':>8} "
        f"{'MF+BP 2sp (Wt)':>15} {'MF+BP 5sp (Wt)':>15} {'MF OOF':>8} {'BP OOF':>8}"
    )
    print(header)
    print("-" * len(header))

    for r in regimes:
        st = "done" if r["status"] == "completed" else f"run {r['progress_pct']:.0f}%"
        m_plan = r["n_models_planned"] if r["n_models_planned"] is not None else "?"
        mod_str = f"{r['n_models_done']}/{m_plan}"

        mf_obs = r["observed_by_ontology"].get("MF", {})
        bp_obs = r["observed_by_ontology"].get("BP", {})
        all_obs = r["observed_combined"]

        mf_tps = mf_obs.get("terms_per_sec_per_split")
        bp_tps = bp_obs.get("terms_per_sec_per_split")
        all_tps = all_obs.get("terms_per_sec_per_split")

        proj = r.get("projections", {}).get("MF+BP", {})
        p2 = fmt_duration(proj.get("weighted_wall_sec_2splits")) if proj else "N/A"
        p5 = fmt_duration(proj.get("weighted_wall_sec_5splits")) if proj else "N/A"

        mf_oof = f"{100 * mf_obs['oof_overall_mean']:.2f}%" if mf_obs.get("oof_overall_mean") is not None else "—"
        bp_oof = f"{100 * bp_obs['oof_overall_mean']:.2f}%" if bp_obs.get("oof_overall_mean") is not None else "—"

        print(
            f"{r['label']:<9} {st:<11} {mod_str:>6} "
            f"{(f'{mf_tps:.4f}' if mf_tps else '—'):>8} "
            f"{(f'{bp_tps:.4f}' if bp_tps else '—'):>8} "
            f"{(f'{all_tps:.4f}' if all_tps else '—'):>8} "
            f"{p2:>15} {p5:>15} {mf_oof:>8} {bp_oof:>8}"
        )

    matched = summary.get("matched_terms_analysis", {})
    if matched:
        print("\n=== Análise por Termo Individual & Decomposição de Viés (Mesmas Funções GO — OOF CWA) ===")
        h2 = f"{'Faixa':<9} {'MF Raw':>8} {'MF Adj':>8} {'MF Bias':>9} {'MF Pos/t':>9} | {'BP Raw':>8} {'BP Adj':>8} {'BP Bias':>9} {'BP Pos/t':>9}"
        print(h2)
        print("-" * len(h2))
        mf_fe = matched.get("MF", {}).get("fixed_effects_debiased", {}).get("oof_cwa", {}).get("by_regime", {})
        bp_fe = matched.get("BP", {}).get("fixed_effects_debiased", {}).get("oof_cwa", {}).get("by_regime", {})
        mf_all = matched.get("MF", {}).get("per_regime_all_terms", {})
        bp_all = matched.get("BP", {}).get("per_regime_all_terms", {})
        for r in regimes:
            lbl = r["label"]
            mc = mf_fe.get(lbl, {})
            bc = bp_fe.get(lbl, {})
            mp = mf_all.get(lbl, {}).get("oof", {}).get("mean_cwa_pos")
            bp = bp_all.get(lbl, {}).get("oof", {}).get("mean_cwa_pos")
            mf_raw_s = f"{100 * mc['raw_mean']:.2f}%" if mc.get("raw_mean") is not None else "—"
            mf_adj_s = f"{100 * mc['adjusted_mean']:.2f}%" if mc.get("adjusted_mean") is not None else "—"
            mf_bia_s = f"{mc['selection_bias_pp']:+.2f}pp" if mc.get("selection_bias_pp") is not None else "—"
            mf_pos_s = f"{mp:.0f}" if mp is not None else "—"
            bp_raw_s = f"{100 * bc['raw_mean']:.2f}%" if bc.get("raw_mean") is not None else "—"
            bp_adj_s = f"{100 * bc['adjusted_mean']:.2f}%" if bc.get("adjusted_mean") is not None else "—"
            bp_bia_s = f"{bc['selection_bias_pp']:+.2f}pp" if bc.get("selection_bias_pp") is not None else "—"
            bp_pos_s = f"{bp:.0f}" if bp is not None else "—"
            print(
                f"{lbl:<9} {mf_raw_s:>8} {mf_adj_s:>8} {mf_bia_s:>9} {mf_pos_s:>9} | "
                f"{bp_raw_s:>8} {bp_adj_s:>8} {bp_bia_s:>9} {bp_pos_s:>9}"
            )

    if missing:
        print(f"\nPendentes ainda não encontrados: {', '.join(missing)}")
    print(f"\nRelatório Markdown : {summary['report_path']}")
    print(f"Figuras            : {Path(summary['figures']['speed_comparison']).parent}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Optimization A1 cluster-size speed runs and generate projections."
    )
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "experiments",
        help="Directory containing experiment folders for auto-discovery.",
    )
    parser.add_argument(
        "--clusterings-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "go_clusterings",
        help="Directory containing GO clustering folders (`clustering-40-*`).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=Path,
        default=None,
        help="Optional explicit list of experiment directories to compare (overrides auto-discovery).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=PROJECT_DIR / "outputs" / "reports" / "optimization_a1_cluster_size_speed.md",
        help="Output path for the Markdown report.",
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=PROJECT_DIR / "outputs" / "reports" / "optimization_a1_cluster_size_speed.json",
        help="Output path for the structured JSON summary.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "reports" / "optimization_a1_figures",
        help="Output directory for generated PNG figures.",
    )
    args = parser.parse_args()

    summary = run_optimization_a1_analysis(
        experiments_dir=args.experiments_dir,
        clusterings_root=args.clusterings_dir,
        report_path=args.report_path,
        json_path=args.json_path,
        figures_dir=args.figures_dir,
        explicit_experiments=args.experiments,
        target_ranges=DEFAULT_A1_RANGES,
    )
    _print_terminal_summary(summary)


if __name__ == "__main__":
    main()

