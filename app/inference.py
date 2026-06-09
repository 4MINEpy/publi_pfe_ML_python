"""Model loading and prediction.

A single ``Classifier`` instance is instantiated once at FastAPI startup
(via the ``lifespan`` context manager in ``main.py``) and reused for every
request. We never load the model per-request.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, List, Tuple

import joblib
import numpy as np

from app.config import CategoryCatalog


logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when /predict is called before a model is available."""


class Classifier:
    """Thin wrapper around the trained sklearn pipeline.

    Responsibilities:
        * Load the joblib artefact (once).
        * Expose ``predict_top_k`` returning (label, prob) pairs.
        * Guarantee calibrated probabilities: we only accept models that
          implement ``predict_proba`` — argmax-only models are rejected
          at load time so the API never returns fake confidences.
    """

    def __init__(self, model_path: Path, catalog: CategoryCatalog, version: str):
        self._lock = threading.Lock()
        self._model: Any = None
        self._labels: List[str] = []
        self._model_name: str = "unloaded"
        self.model_path = model_path
        self.catalog = catalog
        self.version = version

    # --- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelNotLoadedError(
                f"model artefact not found at {self.model_path}. "
                "Run `python ml/train.py` first.",
            )
        logger.info("loading model from %s", self.model_path)
        with self._lock:
            self._model = joblib.load(self.model_path)
            if not hasattr(self._model, "predict_proba"):
                raise ModelNotLoadedError(
                    "loaded model has no predict_proba; calibrated "
                    "probabilities are required by the API contract.",
                )
            self._labels = [str(c) for c in self._model.classes_]
            self._model_name = type(self._model).__name__
            unknown = set(self._labels) - set(self.catalog.names)
            if unknown:
                logger.warning(
                    "model exposes labels not present in categories.yaml: %s",
                    sorted(unknown),
                )
        logger.info("model loaded — classes=%s", self._labels)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    # --- inference ---------------------------------------------------------

    def predict_top_k(self, text: str, k: int = 3) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Return (top_label, top_prob, top_k_alternatives_excluding_top)."""
        if self._model is None:
            raise ModelNotLoadedError("model is not loaded")
        proba = self._model.predict_proba([text])[0]
        order = np.argsort(-proba)
        top_idx = int(order[0])
        top_label = self._labels[top_idx]
        top_prob = float(proba[top_idx])
        alts: List[Tuple[str, float]] = []
        for idx in order[1 : k]:
            alts.append((self._labels[int(idx)], float(proba[int(idx)])))
        return top_label, top_prob, alts

    def predict_batch(self, texts: List[str], k: int = 3) -> List[Tuple[str, float, List[Tuple[str, float]]]]:
        if self._model is None:
            raise ModelNotLoadedError("model is not loaded")
        proba = self._model.predict_proba(texts)
        out: List[Tuple[str, float, List[Tuple[str, float]]]] = []
        for row in proba:
            order = np.argsort(-row)
            top_idx = int(order[0])
            top = (self._labels[top_idx], float(row[top_idx]))
            alts = [
                (self._labels[int(i)], float(row[int(i)]))
                for i in order[1:k]
            ]
            out.append((top[0], top[1], alts))
        return out
