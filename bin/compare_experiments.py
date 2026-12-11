"""
Compare per-cluster OOF validation metrics (OWA, CWA, Overall) between two Phase 1
experiments using `validation_metrics_incremental.json` (works on running experiments).

Usage:
    ./env/bin/python bin/compare_experiments.py --baseline <exp_dir> --candidate <exp_dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ["OWA Score", "CWA Score", "Overall Score"]


def load_oof(exp_dir: Path) -> dict[str, dict]:
    data = json.loads((exp_dir / "validation_metrics_incremental.json").read_text(encoding="utf-8"))
    return {
        v["cluster_id"]: v["oof_validation_main"]
        for v in data.values()
        if "oof_validation_main" in v
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    args = p.parse_args()

    base = load_oof(args.baseline)
    cand = load_oof(args.candidate)
    common = [c for c in cand if c in base]

    header = f"{'cluster':<10}" + "".join(f"{m.split()[0]:>24}" for m in METRICS)
    print(header)
    sums: dict[str, dict[str, list[float]]] = {}
    for cid in common:
        ont = cid.split("_")[0].upper()
        row = f"{cid:<10}"
        for m in METRICS:
            b, c = 100 * base[cid][m], 100 * cand[cid][m]
            row += f"{b:7.2f} -> {c:6.2f} ({c - b:+5.2f})"
            sums.setdefault(ont, {}).setdefault(m, []).append(c - b)
        print(row)

    print("\nMean delta (p.p.) by ontology:")
    for ont, md in sums.items():
        n = len(next(iter(md.values())))
        wins = sum(1 for d in md["Overall Score"] if d > 0)
        deltas = "  ".join(f"{m.split()[0]}={sum(v) / len(v):+.2f}" for m, v in md.items())
        print(f"  {ont} (n={n}, Overall wins={wins}/{n}): {deltas}")


if __name__ == "__main__":
    main()

