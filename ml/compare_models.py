"""Pretty-print a side-by-side benchmark from ``ml/models/metrics.json``.

Run this AFTER ``train.py``. It does no training — it just renders the
JSON that ``train.py`` already wrote, so the table is always consistent
with the artefacts on disk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS = PROJECT_ROOT / "ml" / "models" / "metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    payload = json.loads(args.metrics.read_text())
    rows = []
    for r in payload["results"]:
        rows.append({
            "model": r["name"],
            "accuracy": r["accuracy"],
            "macro_f1": r["macro_f1"],
            "weighted_f1": r["weighted_f1"],
            "cv_macro_f1": (
                f'{r["cv_macro_f1_mean"]:.4f}±{r["cv_macro_f1_std"]:.4f}'
                if r["cv_macro_f1_mean"] is not None else "—"
            ),
            "train_s": r["train_time_s"],
            "p50_ms": r["latency_ms_p50"],
            "p95_ms": r["latency_ms_p95"],
            "size_MB": r["size_mb"],
        })
    df = pd.DataFrame(rows)
    print("\n=== Side-by-side benchmark ===\n")
    print(df.to_string(index=False))
    print(f"\nWinner (highest macro-F1, lowest p95 as tie-breaker): {payload['winner']}")

    print("\n=== Per-class macro-F1 per model ===\n")
    rows = []
    for r in payload["results"]:
        row = {"model": r["name"]}
        for cls, m in r["per_class"].items():
            row[f"{cls}_f1"] = round(m["f1-score"], 4)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
