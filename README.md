# Document Type Classifier

FastAPI microservice that predicts the **type** of a document chunk —
`PAST_STUDY`, `STANDARD`, `NORM`, or `BEST_PRACTICE` — for the
PFE 2026 Spring Boot ingestion pipeline.

> Same domain (finance, banking, tech, AI, SaaS), different *kind* of
> document. The model learns the **writing style** (legal language,
> normative clauses, academic hedging, advisory tone), not the topic.

The admin always has the final say — every response carries
`human_override_required: true` and `/feedback` captures the override for
future retraining.

---

## Quick start (local)

```bash
# 1. Install
python -m venv .venv && . .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Generate data + train all three models
python ml/generate_data.py
python ml/train.py                    # add --skip-embeddings to skip Model C
python ml/compare_models.py           # pretty table from metrics.json

# 3. Configure
cp .env.example .env                  # then edit API_KEY etc.

# 4. Serve
uvicorn app.main:app --reload --port 8000
```

Spring Boot points at `http://localhost:8000` and includes the
`X-API-Key` header. See `docs/API.md` for the full contract.

---

## Run with Docker

```bash
docker build -t doc-classifier:latest .
docker run --rm -p 8000:8000 \
  -e API_KEY=$(openssl rand -hex 24) \
  -e ALLOWED_ORIGINS=http://localhost:8080 \
  doc-classifier:latest
```

The image is a multi-stage build on `python:3.12-slim`, runs as a
non-root user (uid `10001`), and includes a `HEALTHCHECK` against
`/health`.

---

## Re-train from scratch

Everything is reproducible (seeds fixed to `42`):

```bash
python ml/generate_data.py --per-class 1300
python ml/train.py --no-cv           # faster smoke run
python ml/train.py                   # full 5-fold CV
python ml/evaluate.py --model ml/models/model_b_tfidf_svc.joblib
```

Artefacts land in `ml/models/`:

```
ml/models/
├── metrics.json                          # all numbers, machine-readable
├── model_a_tfidf_logreg.joblib
├── model_a_tfidf_logreg_cm.png
├── model_b_tfidf_svc.joblib
├── model_b_tfidf_svc_cm.png
├── model_c_embedding_logreg.joblib       # only if sentence-transformers installed
├── model_c_embedding_logreg_cm.png
└── production.joblib                     # symlink-style copy of the winner
```

The service reads `production.joblib` at startup. To promote a different
candidate just `cp ml/models/<name>.joblib ml/models/production.joblib`
and restart.

---

## Adding / renaming categories

Edit `app/categories.yaml`. The Spring Boot team can do this without
touching any Python:

```yaml
- name: NEW_TYPE
  label: New Type
  description: ...
  aliases: [...]
```

Then re-run `python ml/generate_data.py` (you'll need to add a style
template for the new category in `ml/generate_data.py` — the generator
will WARN and skip otherwise) and re-train.

---

## API at a glance

| Method | Path             | Auth      |
|--------|------------------|-----------|
| GET    | `/health`        | —         |
| GET    | `/categories`    | —         |
| POST   | `/predict`       | X-API-Key |
| POST   | `/predict/batch` | X-API-Key |
| POST   | `/feedback`      | X-API-Key |

Curl example:

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"Article 5. The competent authority shall publish guidelines on data governance.","top_k":3}' | jq
```

Full contract in **[docs/API.md](docs/API.md)**.

---

## Tests, lint, type-check

```bash
pytest -q                              # unit + API tests with stub model
ruff check app ml tests
mypy app
```

The API tests use a deterministic stub classifier (see `tests/conftest.py`),
so they don't need a trained model artefact on disk.

---

## Documentation

- **[docs/CRISP-DM.md](docs/CRISP-DM.md)** — full CRISP-DM walkthrough
  (business → data → modelling → evaluation → deployment).
- **[docs/MODEL_CHOICE.md](docs/MODEL_CHOICE.md)** — side-by-side
  benchmark of the three candidates and the reasoning behind the winner.
- **[docs/API.md](docs/API.md)** — endpoint contract + Spring Boot
  client snippet.

---

## Layout

```
document-classifier/
├── app/
│   ├── main.py              FastAPI app + endpoints
│   ├── config.py            Pydantic settings, dynamic category loader
│   ├── schemas.py           Pydantic v2 request/response models
│   ├── inference.py         Model loading + predict_top_k
│   ├── logging_config.py    Structured JSON logging
│   └── categories.yaml      Dynamic category list (NEVER hardcoded)
├── ml/
│   ├── generate_data.py     Synthetic stylistically-varied chunks
│   ├── train.py             Trains all 3 candidates, saves artefacts + metrics.json
│   ├── evaluate.py          Confusion matrix + reliability curve
│   ├── compare_models.py    Pretty side-by-side table
│   └── models/              .joblib artefacts + confusion-matrix PNGs
├── data/
│   ├── raw/                 documents.csv (generated)
│   └── processed/           train.csv / val.csv / test.csv + feedback.jsonl
├── docs/                    CRISP-DM, MODEL_CHOICE, API
├── tests/                   pytest (API + inference)
├── Dockerfile               multi-stage, slim, non-root
├── .env.example             API_KEY, MODEL_PATH, CATEGORIES_PATH, ...
├── requirements.txt
└── README.md                ← you are here
```
