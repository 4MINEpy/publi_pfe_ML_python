"""Train and benchmark three candidate classifiers.

Models:
    A. TF-IDF (1-2 grams) + Logistic Regression
    B. TF-IDF (1-2 grams) + Linear SVM (LinearSVC) wrapped in
       CalibratedClassifierCV — gives real probabilities the API can return.
    C. Sentence-Transformers (all-MiniLM-L6-v2) embeddings + Logistic
       Regression head.

For each model we report:
    * Accuracy, macro-F1, weighted-F1
    * Per-class precision / recall / F1
    * 5-fold stratified cross-validation mean ± std
    * Training time, p50 / p95 inference latency per single chunk
    * Confusion matrix PNG → ml/models/<name>_cm.png
    * Model size on disk (MB)

Categories are loaded dynamically from ``app/categories.yaml``; we never
hardcode class names here.

Notes on stop words
-------------------
We deliberately do NOT pass ``stop_words='english'`` to the TF-IDF
vectoriser. Words like *shall*, *must*, *article*, *recommend* are exactly
the stylistic cues that distinguish STANDARD / NORM / BEST_PRACTICE — they
are signal, not noise.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CI / Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_catalog  # noqa: E402


SEED = 42
np.random.seed(SEED)


def load_data(csv_path: Path, labels: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["category"].isin(labels)].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 20].reset_index(drop=True)
    return df


def split_data(
    df: pd.DataFrame,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80 / 10 / 10 stratified split, persisted to disk for reproducibility."""
    train, temp = train_test_split(
        df, test_size=0.2, stratify=df["category"], random_state=SEED,
    )
    val, test = train_test_split(
        temp, test_size=0.5, stratify=temp["category"], random_state=SEED,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    return train, val, test


def _latency_ms(model: Any, texts: List[str]) -> Tuple[float, float]:
    """p50 / p95 single-prediction latency in milliseconds."""
    latencies: List[float] = []
    for t in texts[:200]:
        t0 = time.perf_counter()
        model.predict([t])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def _plot_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], out_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax, cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 3)


def _benchmark_predictions(
    model: Any,
    X_test: List[str],
    y_test: np.ndarray,
    labels: List[str],
) -> Dict[str, Any]:
    y_pred = model.predict(X_test)
    p50, p95 = _latency_ms(model, X_test)
    report = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted")),
        "per_class": {lab: report[lab] for lab in labels},
        "latency_ms_p50": p50,
        "latency_ms_p95": p95,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def make_model_a() -> Pipeline:
    """TF-IDF + Logistic Regression — fast, interpretable baseline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=4.0,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )),
    ])


def make_model_b() -> Pipeline:
    """TF-IDF + LinearSVC, calibrated to expose probabilities."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
        )),
        ("clf", CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, random_state=SEED, dual="auto"),
            method="sigmoid",
            cv=5,
        )),
    ])


# ---------------------------------------------------------------------------
# Model C — sentence-transformer wrapper that fits the sklearn API so the
# rest of the pipeline (predict, predict_proba, joblib persistence) is
# uniform across all three models.
# ---------------------------------------------------------------------------

class SentenceEmbeddingClassifier(BaseEstimator, ClassifierMixin):
    """all-MiniLM-L6-v2 embeddings + Logistic Regression head.

    Implemented as a small, self-contained class (rather than an sklearn
    Pipeline) because ``sentence_transformers.SentenceTransformer`` is not
    a stateless transformer that pickles cleanly inside Pipeline.

    Inherits from ``BaseEstimator`` / ``ClassifierMixin`` so it works with
    ``cross_val_score`` (which needs ``get_params`` / ``clone``).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # All __init__ args are stored as-is so sklearn's get_params works.
        self.model_name = model_name

    def _make_head(self) -> LogisticRegression:
        return LogisticRegression(
            max_iter=2000, C=4.0, class_weight="balanced", random_state=SEED,
        )

    def _get_encoder(self) -> Any:
        # Lazily instantiated, never stored on self before fit() so clone()
        # doesn't try to deep-copy the torch model.
        from sentence_transformers import SentenceTransformer  # local import
        return SentenceTransformer(self.model_name)

    def _embed(self, texts: List[str]) -> np.ndarray:
        enc = getattr(self, "encoder_", None) or self._get_encoder()
        self.encoder_ = enc
        return np.asarray(enc.encode(
            list(texts), batch_size=64, show_progress_bar=False, normalize_embeddings=True,
        ))

    def fit(self, X: List[str], y: np.ndarray) -> "SentenceEmbeddingClassifier":
        self.head_ = self._make_head()
        emb = self._embed(X)
        self.head_.fit(emb, y)
        self.classes_ = self.head_.classes_
        return self

    def predict(self, X: List[str]) -> np.ndarray:
        return self.head_.predict(self._embed(X))

    def predict_proba(self, X: List[str]) -> np.ndarray:
        return self.head_.predict_proba(self._embed(X))


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------

def cross_validate(model: Any, X: List[str], y: np.ndarray) -> Tuple[float, float]:
    """5-fold stratified CV macro-F1."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(
        model, X, y, cv=skf, scoring="f1_macro", n_jobs=1,
    )
    return float(scores.mean()), float(scores.std())


def train_and_evaluate(
    name: str,
    model: Any,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: List[str],
    out_dir: Path,
    run_cv: bool,
) -> Dict[str, Any]:
    print(f"\n=== {name} ===")
    X_train, y_train = train_df["text"].tolist(), train_df["category"].to_numpy()
    X_test, y_test = test_df["text"].tolist(), test_df["category"].to_numpy()

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0
    print(f"  trained in {train_time_s:.2f} s")

    bench = _benchmark_predictions(model, X_test, y_test, labels)

    cv_mean: float | None = None
    cv_std: float | None = None
    if run_cv:
        # CV on TRAIN only (test stays held out).
        cv_mean, cv_std = cross_validate(model, X_train, y_train.tolist())
        print(f"  5-fold CV macro-F1: {cv_mean:.4f} +/- {cv_std:.4f}")

    out_path = out_dir / f"{name}.joblib"
    joblib.dump(model, out_path)
    size_mb = _model_size_mb(out_path)
    cm_path = out_dir / f"{name}_cm.png"
    _plot_confusion(
        y_test, bench["y_pred"], labels, cm_path,
        title=f"{name} — confusion matrix",
    )

    print(f"  accuracy     : {bench['accuracy']:.4f}")
    print(f"  macro-F1     : {bench['macro_f1']:.4f}")
    print(f"  weighted-F1  : {bench['weighted_f1']:.4f}")
    print(f"  latency p50  : {bench['latency_ms_p50']:.2f} ms")
    print(f"  latency p95  : {bench['latency_ms_p95']:.2f} ms")
    print(f"  size on disk : {size_mb} MB")

    return {
        "name": name,
        "train_time_s": round(train_time_s, 3),
        "accuracy": round(bench["accuracy"], 4),
        "macro_f1": round(bench["macro_f1"], 4),
        "weighted_f1": round(bench["weighted_f1"], 4),
        "per_class": bench["per_class"],
        "latency_ms_p50": round(bench["latency_ms_p50"], 3),
        "latency_ms_p95": round(bench["latency_ms_p95"], 3),
        "cv_macro_f1_mean": round(cv_mean, 4) if cv_mean is not None else None,
        "cv_macro_f1_std": round(cv_std, 4) if cv_std is not None else None,
        "size_mb": size_mb,
        "model_path": str(out_path),
        "confusion_matrix_path": str(cm_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "documents.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "ml" / "models",
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip Model C (sentence-transformers) if the package isn't available.",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip 5-fold CV (faster smoke runs).",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    labels = sorted(catalog.names)

    df = load_data(args.data, labels=labels)
    print(f"Loaded {len(df)} labelled rows from {args.data}")
    train_df, val_df, test_df = split_data(df, args.processed)
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    results: List[Dict[str, Any]] = []
    results.append(train_and_evaluate(
        "model_a_tfidf_logreg", make_model_a(),
        train_df, test_df, labels, args.out, run_cv=not args.no_cv,
    ))
    results.append(train_and_evaluate(
        "model_b_tfidf_svc", make_model_b(),
        train_df, test_df, labels, args.out, run_cv=not args.no_cv,
    ))

    if not args.skip_embeddings:
        try:
            import sentence_transformers  # noqa: F401
            results.append(train_and_evaluate(
                "model_c_embedding_logreg", SentenceEmbeddingClassifier(),
                train_df, test_df, labels, args.out, run_cv=not args.no_cv,
            ))
        except ImportError:
            print(
                "\nWARNING: sentence-transformers not installed — skipping Model C.\n"
                "         Install with: pip install sentence-transformers"
            )

    # Pick the production model on macro-F1; tie-break on p95 latency.
    winner = sorted(
        results,
        key=lambda r: (-r["macro_f1"], r["latency_ms_p95"]),
    )[0]
    prod_path = args.out / "production.joblib"
    src_model = joblib.load(winner["model_path"])
    joblib.dump(src_model, prod_path)
    print(f"\nProduction model -> {prod_path} ({winner['name']})")

    metrics_path = args.out / "metrics.json"
    metrics_path.write_text(json.dumps({
        "winner": winner["name"],
        "labels": labels,
        "results": results,
    }, indent=2))
    print(f"Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
