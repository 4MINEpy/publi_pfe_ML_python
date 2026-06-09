"""Shared pytest fixtures.

We build a tiny, fully deterministic stub classifier so the API tests
don't depend on a trained joblib artefact being present. The tests cover
the API contract — not model quality, which is the job of ``ml/``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("MODEL_VERSION", "v0.0.0-test")
    monkeypatch.setenv(
        "FEEDBACK_LOG_PATH", str(tmp_path / "feedback.jsonl"),
    )
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://test")
    # Force settings to be re-read.
    from app import config
    config.get_settings.cache_clear()


class StubModel:
    """Mimics a calibrated sklearn classifier with predict_proba."""

    def __init__(self, classes: List[str]):
        self.classes_ = np.array(sorted(classes))

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        rows: List[List[float]] = []
        n = len(self.classes_)
        for t in texts:
            t_low = t.lower()
            scores = np.ones(n) * 0.05
            for i, c in enumerate(self.classes_):
                # Lightweight keyword routing — good enough to make
                # the predicted_category deterministic in tests.
                if c == "STANDARD" and ("shall" in t_low or "iso" in t_low):
                    scores[i] = 0.80
                elif c == "NORM" and ("article" in t_low or "directive" in t_low):
                    scores[i] = 0.80
                elif c == "PAST_STUDY" and ("hypothesis" in t_low or "methodology" in t_low):
                    scores[i] = 0.80
                elif c == "BEST_PRACTICE" and ("recommend" in t_low or "playbook" in t_low):
                    scores[i] = 0.80
            scores = scores / scores.sum()
            rows.append(scores.tolist())
        return np.array(rows)


@pytest.fixture
def stub_classes() -> List[str]:
    return ["BEST_PRACTICE", "NORM", "PAST_STUDY", "STANDARD"]


@pytest.fixture
def client(stub_classes: List[str], tmp_path: Path):
    """TestClient with a stubbed classifier injected in-place."""
    from fastapi.testclient import TestClient
    from app import config
    from app.inference import Classifier
    from app.main import app

    # Point MODEL_PATH at a real file we won't actually open — we replace
    # the loaded model below.
    fake_model = tmp_path / "production.joblib"
    fake_model.write_bytes(b"\x00")
    os.environ["MODEL_PATH"] = str(fake_model)
    config.get_settings.cache_clear()

    catalog = config.load_catalog()
    classifier = Classifier(model_path=fake_model, catalog=catalog, version="v0.0.0-test")
    classifier._model = StubModel(stub_classes)  # type: ignore[attr-defined]
    classifier._labels = list(StubModel(stub_classes).classes_)  # type: ignore[attr-defined]
    classifier._model_name = "StubModel"  # type: ignore[attr-defined]

    with TestClient(app) as c:
        # Override the lifespan-loaded classifier with our stub.
        c.app.state.classifier = classifier
        c.app.state.catalog = catalog
        c.app.state.settings = config.get_settings()
        yield c
