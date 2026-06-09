"""End-to-end API tests using a stub classifier (see conftest.py)."""
from __future__ import annotations


HEADERS = {"X-API-Key": "test-key"}


def test_health_ok(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "StubModel"
    assert body["version"] == "v0.0.0-test"
    assert body["categories_version"]


def test_categories_endpoint_is_dynamic(client) -> None:
    r = client.get("/categories")
    assert r.status_code == 200
    body = r.json()
    names = {c["name"] for c in body["categories"]}
    # Names come from the YAML, NOT from any hardcoded list.
    assert {"PAST_STUDY", "STANDARD", "NORM", "BEST_PRACTICE"} <= names
    # Every entry should have label + description + aliases.
    for c in body["categories"]:
        assert c["label"] and c["description"]
        assert isinstance(c["aliases"], list)


def test_predict_happy_path_standard(client) -> None:
    text = "Clause 4.2 The implementer SHALL comply with ISO/IEC 27001 requirements."
    r = client.post("/predict", json={"text": text, "top_k": 3}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_category"] == "STANDARD"
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["alternatives"]) == 2
    assert body["human_override_required"] is True
    # Probabilities should sum to ~1 across top + alts.
    total = body["confidence"] + sum(a["confidence"] for a in body["alternatives"])
    assert total <= 1.0 + 1e-6


def test_predict_happy_path_norm(client) -> None:
    text = (
        "Article 5. Pursuant to this Directive, the competent authority shall "
        "supervise the implementation and require remediation."
    )
    r = client.post("/predict", json={"text": text}, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["predicted_category"] == "NORM"


def test_predict_rejects_short_text(client) -> None:
    r = client.post("/predict", json={"text": "too short"}, headers=HEADERS)
    assert r.status_code == 422


def test_predict_rejects_empty_text(client) -> None:
    r = client.post("/predict", json={"text": "   "}, headers=HEADERS)
    assert r.status_code == 422


def test_predict_requires_api_key(client) -> None:
    text = "Clause 4.2 The implementer SHALL comply with ISO/IEC 27001 requirements."
    r = client.post("/predict", json={"text": text})  # no header
    assert r.status_code == 401


def test_predict_rejects_extra_fields(client) -> None:
    r = client.post(
        "/predict",
        json={"text": "x" * 30, "top_k": 3, "extra": "no"},
        headers=HEADERS,
    )
    assert r.status_code == 422


def test_predict_batch(client) -> None:
    text_norm = "Article 5. The competent authority shall publish guidelines."
    text_bp = "We recommend a phased rollout; this playbook captures lessons learned."
    r = client.post("/predict/batch", json={
        "items": [
            {"text": text_norm, "top_k": 2},
            {"text": text_bp, "top_k": 2},
        ],
    }, headers=HEADERS)
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["predicted_category"] == "NORM"
    assert preds[1]["predicted_category"] == "BEST_PRACTICE"


def test_feedback_records_admin_choice(client, tmp_path) -> None:
    text = "Article 5. The competent authority shall publish guidelines."
    body = {
        "text": text,
        "predicted_category": "NORM",
        "chosen_category": "STANDARD",
        "admin_id": "admin-42",
        "confidence": 0.72,
    }
    r = client.post("/feedback", json=body, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["stored"] is True
    assert r.json()["feedback_id"]


def test_feedback_rejects_unknown_category(client) -> None:
    r = client.post("/feedback", json={
        "text": "x" * 30,
        "predicted_category": "NORM",
        "chosen_category": "MADE_UP_CATEGORY",
        "admin_id": "admin-42",
    }, headers=HEADERS)
    assert r.status_code == 422


def test_feedback_accepts_alias(client) -> None:
    # 'regulation' is an alias of NORM in categories.yaml — should be accepted.
    r = client.post("/feedback", json={
        "text": "x" * 30,
        "predicted_category": "NORM",
        "chosen_category": "regulation",
        "admin_id": "admin-42",
    }, headers=HEADERS)
    assert r.status_code == 200
