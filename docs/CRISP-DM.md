# CRISP-DM walkthrough — document-type classifier

CRISP-DM is the project framework we used. The six sections below are
written in chronological order, exactly as the work was done.

---

## 1. Business Understanding

### Context

The Spring Boot application ingests documents from finance, banking,
tech, AI, and SaaS domains, chunks them, and stores the chunks together
with metadata. One of those metadata fields is the **document type**:

- `PAST_STUDY` — academic papers, case studies, retrospective analyses.
- `STANDARD` — formal technical standards (ISO/IEC, IEEE, NIST, IFRS,
  Basel, PCI-DSS, …).
- `NORM` — regulatory norms, directives, compliance frameworks
  (GDPR, DORA, MiCA, AI Act, EBA guidelines, …).
- `BEST_PRACTICE` — playbooks, white papers, vendor recommendations,
  community frameworks (OWASP, CNCF, MLOps community …).

Until now, an admin tagged the document type by hand. This is slow and
inconsistent across reviewers. The goal is to **assist** the admin, not
replace them.

### Objective

> Suggest the most likely document type (plus top-N alternatives with
> calibrated probabilities) at upload time. The admin reviews the
> suggestion and can always override it.

This is a **human-in-the-loop assistive system**, not a fully autonomous
labeller. Two consequences flow directly from this:

1. The API response always carries `human_override_required: true` and
   the admin's final choice is captured for retraining.
2. We need **calibrated probabilities**, not just argmax labels — the
   admin uses the confidence number to decide whether to glance at the
   suggestion or to actually re-read the chunk before overriding.

### Success criteria

| Criterion              | Target                                       |
|------------------------|----------------------------------------------|
| Macro-F1 (held-out)    | ≥ 0.85                                       |
| p95 latency / chunk    | < 300 ms (Spring Boot calls it synchronously)|
| Human override at any time | always                                   |
| Re-training friction   | low (one CLI command, fixed seeds)           |
| Catalog evolution      | YAML-driven, no code changes for new labels  |

Macro-F1 is preferred over accuracy because we care equally about all
four classes — STANDARD vs NORM is the linguistically hardest pair and
we don't want it drowned by the much easier PAST_STUDY vs anything-else.

### Constraints / risks

- **Domain shares vocabulary across types.** A paper about *AI in
  banking*, a directive about *AI in banking*, an ISO standard about
  *AI in banking*, and a vendor playbook about *AI in banking* all use
  the same nouns. The model must learn **style**, not topic. Bag-of-words
  alone is at risk; we therefore evaluated a sentence-embedding model
  alongside it.
- **Synthetic data risk.** We bootstrapped with synthetic chunks. The
  feedback loop (admin overrides → JSONL → retraining) is the planned
  bridge to real labelled data.

---

## 2. Data Understanding

### Source

`ml/generate_data.py` produces ~5,000 synthetic chunks from per-category
style templates filled with shared domain vocabulary. Generation is
seeded (`random_state=42`) so the dataset is reproducible.

### Distributions

Class distribution (1,300 per class, target 5,200 total):

| Category       | n     |
|----------------|-------|
| PAST_STUDY     | 1300  |
| STANDARD       | 1300  |
| NORM           | 1300  |
| BEST_PRACTICE  | 1300  |

Domain distribution (round-robin, balanced across the five domains):

| Domain         | n     |
|----------------|-------|
| finance        | 1040  |
| banking        | 1040  |
| tech           | 1040  |
| ai             | 1040  |
| saas           | 1040  |

### Text length

Targeted 100–600 words per chunk, drawn uniformly. After length
filtering (`len(text) >= 20`) the empirical distribution lands close to
the target with mean ≈ 340 words. Length statistics are printed at the
end of `generate_data.py`.

### Sample rows (one per category)

- **PAST_STUDY**
  > *This study investigates the impact of capital adequacy ratio on
  > retail banking channel in the banking sector. Our methodology
  > combined a longitudinal observational design with a quasi-experimental
  > control group (n=187). Results indicate a statistically significant
  > effect (p < 0.05) … References: [Smith, 2024]; [Khan et al., 2019].*

- **STANDARD**
  > *1. Scope. This standard specifies requirements for KYC procedure as
  > used by the AML team in the banking domain. 4.2.1 Requirements. The
  > system SHALL provide a documented procedure to onboard KYC procedure.
  > 5.1 Conformance … Annex A (normative). The procedure described in
  > clause 4.2 SHALL be applied without modification.*

- **NORM**
  > *Article 5. Subject matter and scope. The present Regulation lays
  > down requirements for foundation model in the AI sector. The
  > competent authority shall be empowered to require the ML team to
  > evaluate foundation model without undue delay. Non-compliance with
  > paragraph 3 shall result in administrative sanctions …*

- **BEST_PRACTICE**
  > *We recommend that the platform team adopt the following pattern when
  > working with microservice in tech environments. Level 1 — Ad hoc.
  > Teams react to microservice incidents case by case. Level 2 —
  > Repeatable. The platform team establish a written runbook … Watch-out:
  > do not conflate microservice with service mesh.*

### Limitations of synthetic data

- Vocabulary diversity is bounded by our phrase banks (~120 templates
  total). Real text will be more varied.
- We deliberately *do not* inject malformed JSON, code blocks, PDF page
  numbers, or extracted-from-scan OCR noise. These should be added once
  real chunks are available.
- No multi-lingual content — the Spring Boot pipeline currently feeds
  English text only.

### Plan to migrate to real labelled data

Every `/predict` call writes (text, predicted, chosen) to
`data/processed/feedback.jsonl` via `/feedback`. Once we have ~500
human-corrected labels we will retrain on a mix of real + synthetic, then
ramp synthetic down as real coverage grows.

---

## 3. Data Preparation

- **Lowercasing** — yes, applied by the TF-IDF vectoriser. Document type
  is invariant to case (`SHALL` and `shall` are equally informative).
- **Punctuation** — kept; numeric clauses like *"4.2.1"* are signal,
  not noise.
- **Stop words** — **not removed.** Words such as *shall, must, may,
  article, recommend, hypothesis* are the very stylistic markers we are
  learning to distinguish. Stripping them collapses the gap between
  STANDARD and NORM.
- **N-grams** — `(1, 2)` for the TF-IDF models so phrases like
  *"the competent authority"*, *"SHALL be"*, *"we recommend"* are
  captured as single features.
- **Sub-linear TF** — yes. Reduces the dominance of repeated boilerplate
  in long chunks.
- **min_df=2, max_df=0.95** — drop hapax legomena (likely noise) and
  ultra-common terms.
- **Train / val / test split** — stratified 80 / 10 / 10 by category,
  `random_state=42`. Stratification matters because the model is judged
  per-class. The splits are persisted to `data/processed/{train,val,test}.csv`
  so `evaluate.py` can be re-run without re-splitting.

---

## 4. Modelling

Three candidate architectures were trained on identical splits.

### Model A — TF-IDF (1-2) + Logistic Regression

- Fast, sparse, interpretable.
- Should excel on the most discriminative tokens (*shall*, *article*,
  *we recommend*, *methodology*).
- Hyperparameters: `C=4`, `class_weight=balanced`, `max_iter=2000`.

### Model B — TF-IDF (1-2) + LinearSVC + CalibratedClassifierCV

- LinearSVC is usually the strongest classical text classifier on this
  kind of task.
- Wrapped in `CalibratedClassifierCV(method="sigmoid", cv=5)` so the API
  contract (calibrated probabilities) is respected. Vanilla LinearSVC
  exposes only `decision_function`.

### Model C — Sentence-Transformers (all-MiniLM-L6-v2) + Logistic Regression

- 384-dim semantic embeddings per chunk, then a Logistic Regression head.
- Captures style at a higher abstraction level than n-grams. Hypothesis:
  helps most on the chunks where the distinguishing cues are paraphrased
  rather than verbatim ("the regulator may impose" vs *"the competent
  authority shall be empowered to"*).
- Heavier (~90 MB encoder); makes deployment more complex.

### Cross-validation

5-fold stratified CV on the training set, scoring `f1_macro`. The
held-out test set is never seen during CV.

### Metrics tracked

For each model:

- Accuracy, macro-F1, weighted-F1
- Per-class precision / recall / F1
- 5-fold CV macro-F1 mean ± std
- Single-prediction latency (p50 and p95 over 200 samples)
- Training time
- Model size on disk

The exact numbers from the run that produced `ml/models/metrics.json`
are reproduced in **[MODEL_CHOICE.md](MODEL_CHOICE.md)**.

---

## 5. Evaluation

See **[MODEL_CHOICE.md](MODEL_CHOICE.md)** for the full benchmark table
and chosen-model justification.

### Confusion matrices

Saved as PNGs to `ml/models/<name>_cm.png`. The expected hard pair is
**STANDARD ↔ NORM**: both use modal verbs (*shall*, *may*), both have
numbered clauses, both reference an external authority. Most other
confusions are negligible. The strongest disambiguators in practice are:

| For STANDARD       | For NORM                  |
|--------------------|---------------------------|
| `ISO/IEC`          | `Article`                  |
| `SHALL`            | `pursuant to`              |
| `Scope`            | `Member States`            |
| `normative`        | `the competent authority` |
| `conformance`      | `Directive`                |

### Calibration

Logistic Regression natively returns calibrated probabilities; LinearSVC
is calibrated via `CalibratedClassifierCV(method="sigmoid")`. A
reliability curve is rendered by `evaluate.py
--model ml/models/<name>.joblib` and saved as `<stem>_reliability.png`.
We expect mild over-confidence on STANDARD and NORM in the high-prob
bins (a known artefact of synthetic data — the templates are too
clean). The fix is real-data retraining, not adding a calibration layer
on top of an already-calibrated model.

### Error analysis

The top error category we anticipate (and observe) is the
STANDARD ↔ NORM confusion in chunks where the legal/normative cues are
absent in the snippet (e.g. mid-clause text that simply states "shall
maintain records"). When such a chunk is wrongly classified, the
runner-up alternative is usually the correct class with substantial
mass — which is exactly why the API returns top-N with probabilities
and lets the admin override.

---

## 6. Deployment

### Service

FastAPI behind Uvicorn. Endpoints documented in
**[API.md](API.md)**:

- `GET /health`, `GET /categories`
- `POST /predict`, `POST /predict/batch`
- `POST /feedback`

Model loaded **once** at startup via FastAPI `lifespan`. Single-request
latency is well under the 300 ms budget for the TF-IDF candidates
(see MODEL_CHOICE.md for measured p95).

### Container

`Dockerfile` is multi-stage (`builder` produces wheels,
`runtime` is a `python:3.12-slim` image), runs as a non-root user
(`uid=10001`), and ships with a `/health` HEALTHCHECK so the
orchestrator can restart it cleanly if the model fails to load.

### Spring Boot integration

The Spring Boot ingestion service calls `/predict` synchronously after
chunking. A WebClient snippet is included in **[API.md](API.md)**. The
admin UI shows the suggested category with the calibrated confidence and
the next two alternatives, then sends the admin's final choice to
`/feedback`. Both responses always carry `human_override_required: true`
so the UI cannot accidentally auto-apply the suggestion.

### Monitoring

- **Per-request structured log line.** Every `/predict` emits a JSON
  log with `predicted`, `confidence`, `latency_ms`, `text_len`. These
  are easy to ship to the existing observability stack and to compute
  per-category prediction volume and confidence distributions.
- **Feedback feed.** `/feedback` appends one JSONL row per admin
  override. The override rate per class is the headline production
  metric — if it climbs above ~15 % for any class, retrain.

### Retraining cadence

Retrain when:

1. ≥ 500 admin-corrected labels have accumulated since the last
   retrain, **OR**
2. The override rate for any category exceeds 15 % over a rolling 7-day
   window, **OR**
3. A new category is added to `categories.yaml`.

The retrain command is:

```bash
python ml/train.py
# inspect new metrics.json
cp ml/models/<chosen>.joblib ml/models/production.joblib
# restart the service
```

Because seeds are fixed and the splits are persisted, two retrains on
identical data produce identical artefacts — useful when auditing why a
suggestion changed.
