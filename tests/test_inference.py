"""Unit tests for the Classifier wrapper and config loading."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from app.config import load_catalog
from app.inference import Classifier, ModelNotLoadedError


class _ProbaModel:
    classes_ = np.array(["BEST_PRACTICE", "NORM", "PAST_STUDY", "STANDARD"])

    def predict_proba(self, texts):
        return np.array([[0.05, 0.05, 0.05, 0.85] for _ in texts])


class _ArgmaxOnlyModel:
    """Models without predict_proba must be rejected at load time."""
    classes_ = np.array(["A", "B"])

    def predict(self, texts):
        return np.array(["A"] * len(texts))


def test_catalog_loads_from_yaml() -> None:
    catalog = load_catalog()
    assert catalog.version
    names = catalog.names
    assert {"PAST_STUDY", "STANDARD", "NORM", "BEST_PRACTICE"} <= set(names)


def test_catalog_alias_lookup_is_case_insensitive() -> None:
    catalog = load_catalog()
    assert catalog.get("regulation") is not None
    assert catalog.get("REGULATION").name == "NORM"
    assert catalog.get("standard").name == "STANDARD"


def test_classifier_rejects_uncalibrated_models(tmp_path: Path) -> None:
    p = tmp_path / "bad.joblib"
    joblib.dump(_ArgmaxOnlyModel(), p)
    c = Classifier(model_path=p, catalog=load_catalog(), version="v0")
    with pytest.raises(ModelNotLoadedError):
        c.load()


def test_classifier_loads_and_predicts(tmp_path: Path) -> None:
    p = tmp_path / "good.joblib"
    joblib.dump(_ProbaModel(), p)
    c = Classifier(model_path=p, catalog=load_catalog(), version="v0")
    c.load()
    label, prob, alts = c.predict_top_k("any text", k=3)
    assert label == "STANDARD"
    assert 0.0 <= prob <= 1.0
    assert prob == pytest.approx(0.85)
    assert len(alts) == 2


def test_classifier_raises_when_not_loaded(tmp_path: Path) -> None:
    c = Classifier(model_path=tmp_path / "missing.joblib",
                   catalog=load_catalog(), version="v0")
    with pytest.raises(ModelNotLoadedError):
        c.load()
    with pytest.raises(ModelNotLoadedError):
        c.predict_top_k("text")


def test_classifier_batch(tmp_path: Path) -> None:
    p = tmp_path / "good.joblib"
    joblib.dump(_ProbaModel(), p)
    c = Classifier(model_path=p, catalog=load_catalog(), version="v0")
    c.load()
    out = c.predict_batch(["a", "b", "c"], k=2)
    assert len(out) == 3
    assert all(o[0] == "STANDARD" for o in out)
    assert all(len(o[2]) == 1 for o in out)  # k=2 → 1 alternative
