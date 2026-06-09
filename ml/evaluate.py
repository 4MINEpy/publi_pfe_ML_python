"""Re-evaluate a saved model on the held-out test split.

Use case
--------
You trained a batch of models with ``train.py`` and want to drill into one
of them later — confusion matrix, per-class report, calibration curve —
without re-training. ``evaluate.py`` reads ``data/processed/test.csv`` and
the requested ``.joblib`` model, then prints / plots everything.

    python ml/evaluate.py --model ml/models/model_b_tfidf_svc.joblib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_catalog  # noqa: E402


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], out: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix — held-out test")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_calibration(model: Any, X: List[str], y: np.ndarray, labels: List[str], out: Path) -> None:
    """One-vs-rest reliability curve for every class."""
    if not hasattr(model, "predict_proba"):
        return
    proba = model.predict_proba(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, lab in enumerate(labels):
        binary_true = (y == lab).astype(int)
        prob_pos = proba[:, list(model.classes_).index(lab)]
        frac_pos, mean_pred = calibration_curve(binary_true, prob_pos, n_bins=10)
        ax.plot(mean_pred, frac_pos, marker="o", label=lab)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability curve (1-vs-rest)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path,
        default=PROJECT_ROOT / "ml" / "models" / "production.joblib",
    )
    parser.add_argument(
        "--test", type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "test.csv",
    )
    parser.add_argument(
        "--out", type=Path,
        default=PROJECT_ROOT / "ml" / "models",
    )
    args = parser.parse_args()

    labels = sorted(load_catalog().names)
    model = joblib.load(args.model)
    test = pd.read_csv(args.test)
    X, y = test["text"].astype(str).tolist(), test["category"].to_numpy()

    y_pred = model.predict(X)
    print("\n--- Classification report ---")
    print(classification_report(y, y_pred, labels=labels, digits=4, zero_division=0))

    stem = args.model.stem
    _plot_confusion(y, y_pred, labels, args.out / f"{stem}_cm_eval.png")
    _plot_calibration(model, X, y, labels, args.out / f"{stem}_reliability.png")
    print(f"Confusion matrix -> {args.out / f'{stem}_cm_eval.png'}")
    print(f"Reliability curve -> {args.out / f'{stem}_reliability.png'}")


if __name__ == "__main__":
    main()
