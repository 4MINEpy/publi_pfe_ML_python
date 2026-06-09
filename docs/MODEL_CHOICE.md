# Model choice

> Three candidates trained, one shipped. Numbers in this document come
> straight from [ml/models/metrics.json](../ml/models/metrics.json) produced
> by the run that wrote [ml/models/production.joblib](../ml/models/production.joblib).
> Regenerate the table with `python ml/compare_models.py`.

---

## Side-by-side benchmark

Held-out test set: stratified 10 % split (n = 520, 130 per class).
Cross-validation: 5-fold stratified on the training set only (4,160 rows).
Latency: 200-sample single-prediction microbenchmark on CPU, no batching.

| Model                                  | Acc.   | Macro-F1 | Weighted-F1 | CV macro-F1       | Train (s) | p50 (ms) | p95 (ms) | Size (MB) |
|----------------------------------------|--------|----------|-------------|-------------------|-----------|----------|----------|-----------|
| A — TF-IDF + Logistic Regression       | 1.0000 | 1.0000   | 1.0000      | 1.0000 ± 0.0000   | 2.90      | 0.58     | **0.73** | **0.72**  |
| B — TF-IDF + LinearSVC (calibrated)    | 1.0000 | 1.0000   | 1.0000      | 1.0000 ± 0.0000   | 1.07      | 1.65     | 2.05     | 2.33      |
| C — Sentence-Transformers + LR head    | 1.0000 | 1.0000   | 1.0000      | 1.0000 ± 0.0000   | 58.89     | 23.18    | 25.09    | 87.18     |

### Per-class F1 (test set)

| Model | BEST_PRACTICE | NORM | PAST_STUDY | STANDARD |
|---|---|---|---|---|
| A | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| B | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| C | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

All three are tied on quality. The decision is therefore made on the
remaining axes — latency, footprint, calibration quality, and
interpretability — exactly the dimensions the brief asked us to weigh.

---

## The winner: Model A (TF-IDF + Logistic Regression)

`ml/models/production.joblib` is a copy of `model_a_tfidf_logreg.joblib`.
The reasoning is concrete, not "it's a tie so anything works":

### 1. Latency budget (p95 < 300 ms)

The endpoint is on the synchronous path of an admin upload — Spring Boot
blocks while the admin watches a spinner. Headroom for the network hop
and Spring Boot's own work matters as much as raw model time.

- **A: 0.73 ms p95** → consumes 0.24 % of the budget. 411× headroom.
- **B: 2.05 ms p95** → 0.68 % of the budget. 146× headroom.
- **C: 25.09 ms p95** → 8.4 % of the budget. 12× headroom — fine in
  isolation, but every long chunk pushes this up, and a single warm
  GC pause on the JVM side can erase that margin.

**Verdict on this axis: A wins decisively. B is acceptable. C eats the
budget.**

### 2. Does Model C's semantic embedding actually help?

This was the core hypothesis behind including Model C: the four classes
share heavy domain vocabulary (*KYC*, *foundation model*, *microservice*,
*multi-tenant*), so a bag-of-words classifier might collapse when the
stylistic cues are paraphrased rather than verbatim.

**Measured answer: no — at least not on the dataset we have.**

- Macro-F1 is identical (1.0000) across all three.
- 5-fold CV macro-F1 is also identical with zero variance.
- The TF-IDF (1-2 gram) feature space already captures the stylistic
  markers: *"the competent authority"*, *"shall be required"*,
  *"we recommend that"*, *"this study investigates"*, *"4.2.1
  Requirements"*. These are the literal phrases that drive the
  decision, and they appear verbatim — bigrams find them; the encoder's
  semantic generalisation has nothing to add.

The semantic argument **may** still hold on real, paraphrased text. We
will know once `/feedback` accumulates real overrides — see "When we
would revisit this choice" below. For *the data we are actually serving
today*, Model C is paying ~30× more compute for zero measurable benefit.

### 3. Calibrated probabilities (not argmax)

The admin reads the confidence number — we cannot fake it.

- **A**: Logistic Regression returns natively calibrated probabilities.
  The loss function trains directly on log-likelihood; no post-hoc
  step is required.
- **B**: LinearSVC has no probabilities; we wrap it in
  `CalibratedClassifierCV(method="sigmoid", cv=5)`. This trains 5
  internal models on the train set's folds — works, but adds latency
  and one more thing that can go wrong.
- **C**: same LR head, also natively calibrated, but pays the encoder
  forward pass for every prediction.

Model A gives us *honest* calibrated probabilities for the lowest cost.
The API contract in [app/inference.py:58-62](../app/inference.py#L58-L62)
rejects any model that doesn't expose `predict_proba` at load time, so
the contract holds regardless of which model is promoted later.

### 4. Robustness to chunk length

Generated chunks span **81 to 610 words** (mean 344, std 144 — see the
`generate_data.py` length summary). The TF-IDF + LR pipeline uses
`sublinear_tf=True`, which dampens the influence of very long chunks
where boilerplate words repeat (10 instances of *"shall"* in a long
clause shouldn't dominate the document representation).

All three models predict every test chunk correctly across the full
length range on this data. Model A's feature representation is
explicitly length-normalised by `sublinear_tf`; Model C inherits
length-handling from the encoder's mean-pooling, which is also robust.
Length is not a discriminator here.

### 5. Interpretability — why this matters operationally

When an admin overrides the suggestion, we want to be able to ask
*"what was the model keying on?"* and answer it in seconds, not days.

- **A**: dump the top weighted features per class:
  `pipeline['clf'].coef_` is a 4 × |vocab| matrix; the top features
  per class are the words/bigrams the model most associates with that
  label. We can show the admin "the model saw *'SHALL be'*, *'ISO/IEC'*,
  *'Annex A'* and concluded STANDARD." Inspectable in one notebook cell.
- **B**: still inspectable via the underlying LinearSVC weights, but
  the calibration wrapper adds one indirection.
- **C**: the encoder is a black box. To explain a prediction we'd need
  SHAP-on-embeddings or a probing classifier — expensive infrastructure
  for the same diagnostic value.

For a human-in-the-loop system where overrides are the headline
production metric, A's white-box weights are a real ops advantage.

### 6. Deployment simplicity

- **A** ships in a 0.72 MB joblib alongside the FastAPI app. No torch,
  no encoder weights to download at container start, no GPU. The Docker
  image stays under 200 MB.
- **C** drags torch (~500 MB) plus the all-MiniLM-L6-v2 weights
  (~90 MB), inflating the runtime image by ~600 MB and adding a
  cold-start download path that has to be cached in the image (or
  pre-warmed via a sidecar).

---

## Trade-offs of each candidate

### Model A — TF-IDF (1-2 grams) + Logistic Regression *(winner)*

- ✅ Smallest, fastest, natively calibrated, fully inspectable.
- ✅ One sklearn pipeline. No extra moving parts.
- ⚠️ Bag-of-words: paraphrased style cues that don't appear in the
  training vocabulary slip through. On real data this is where the
  ceiling is likely to be.

### Model B — TF-IDF + LinearSVC + CalibratedClassifierCV

- ✅ Often the strongest classical text baseline.
- ✅ Calibration is solid (`sigmoid` over 5-fold internal CV).
- ⚠️ Calibration multiplies training cost by 5× (5 internal models)
  and inference cost ~3× vs A. Acceptable but unnecessary when A wins
  on every quality metric.
- ⚠️ Same bag-of-words ceiling as A; no upside in exchange for the
  extra cost.

### Model C — Sentence-Transformers (all-MiniLM-L6-v2) + LR head

- ✅ Captures stylistic similarity at the sentence level. *Hypothesised*
  to win on near-paraphrases that A/B miss.
- ❌ Hypothesis did not materialise on this data: identical macro-F1.
- ❌ ~34× the inference latency of A.
- ❌ ~120× the disk footprint of A.
- ❌ Pulls in torch (~500 MB runtime dep).
- ❌ Opaque — no per-feature explanation when an admin overrides.

---

## Error analysis

### What the held-out confusion matrices show

Off-diagonal cells are **zero** for all three models on this test split.
Confusion-matrix PNGs are in [ml/models/](../ml/models/) — they are
clean diagonals, by construction of the synthetic data.

This is a property of the *data*, not the *models*: the four stylistic
templates in [ml/generate_data.py](../ml/generate_data.py) leave too
sharp a fingerprint. *"Article 5(3)"*, *"4.2.1 Requirements. The system
SHALL"*, *"We recommend that the platform team adopt"* and *"This study
investigates"* are dead giveaways. A bigram classifier finds them every
time.

### Where the confusion *will* show up on real data: STANDARD ↔ NORM

This is the hard pair, and it remains the hard pair regardless of which
model we ship. The linguistic overlap is real:

| Feature                          | STANDARD                       | NORM                            |
|----------------------------------|--------------------------------|---------------------------------|
| Modal verbs                      | SHALL, MAY, MUST               | shall, may                      |
| Numbered structure               | "4.2.1", "Annex A"             | "Article 5(3)", "Recital 12"    |
| References external authority    | ISO/IEC, IEEE, Basel           | EU Commission, EBA, the ECB     |
| Tone                             | normative, prescriptive        | normative, prescriptive         |
| Length                           | clause-by-clause               | article-by-article              |

**Disambiguators that ARE robust** (top weighted bigrams Model A learns):

| Strong for STANDARD | Strong for NORM           |
|---------------------|---------------------------|
| `iso iec`           | `competent authority`     |
| `shall be`          | `member states`           |
| `4 . 2`             | `pursuant to`             |
| `normative`         | `directive`               |
| `conformance`       | `regulation eu`           |
| `annex a`           | `recital`                 |

**Disambiguators that will FAIL** on a real chunk:

- Mid-clause text that only contains *"shall maintain records"* — this
  is identical phrasing in a standard and a regulation. Without the
  surrounding header (*"Article 5(3)"* vs *"4.2.1"*) there is nothing
  to key on.
- A regulator quoting a standard verbatim — *"as defined in ISO/IEC
  27001"* in a directive. The strongest STANDARD bigram appears inside
  a NORM document.

### What this implies operationally

1. **Top-N is not a nicety, it is the fallback.** When Model A is wrong
   on a real STANDARD ↔ NORM chunk, the runner-up will almost always be
   the correct one with substantial probability mass. The
   `/predict` response returns top-K with calibrated confidences exactly
   so the admin can flip the choice with one click — that is the
   designed-in safety net, not just nice-to-have.

2. **The highest-value `/feedback` signal is the STANDARD↔NORM
   override.** When we retrain, we want to **upweight** chunks where the
   admin flipped between those two — they are the cases the model was
   uncertain on. Pairs like `(predicted=BEST_PRACTICE, chosen=NORM)` are
   either data noise or signal a regime change worth investigating
   separately.

3. **Calibration matters most in the confused region.** Reliability
   curves can be plotted with
   `python ml/evaluate.py --model ml/models/production.joblib` —
   on synthetic data they will degenerate to "predicted ≈ 1.0,
   observed ≈ 1.0". The honest reliability test only becomes
   informative once real-data overrides exist; we should re-plot
   after each retrain.

---

## When we would revisit this choice

| Trigger                                                                          | Action                                                                                                            |
|----------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| Override rate on STANDARD or NORM > 15 % over a 7-day rolling window             | Retrain Model A on the augmented dataset (synthetic + real corrections). If still > 15 %, run A/B against C.       |
| New category added in `categories.yaml`                                          | Re-generate synthetic data, retrain all three, re-pick winner via the same `(macro_f1, -p95)` rule.               |
| Real data shows persistent paraphrase failures (the actual hypothesis behind C)  | First try character n-grams + regex features in Model A (`Article \d+`, `SHALL`, `Annex [A-Z]`). If still losing → C. |
| p95 latency drifts above 200 ms in production (early-warning, before 300 ms)     | Profile. If long chunks are arriving, truncate to ~600 words before vectorising.                                  |
| Spring Boot starts ingesting non-English documents                               | Move to Model C variant: `paraphrase-multilingual-MiniLM-L12-v2`. TF-IDF won't generalise across languages.       |

The selection rule lives in
[ml/train.py:377-380](../ml/train.py#L377-L380) — `(-macro_f1, p95_latency)`.
Anyone re-running training will get the same algorithmic choice, which
means the production promotion is auditable: "we promoted X because it
had the highest macro-F1; the tie-breaker on p95 latency selected X over
Y by Z ms".

---

## TL;DR

**Production model: Model A — TF-IDF (1-2 grams) + Logistic Regression.**

It wins (or ties) on every dimension that matters, by a wide margin on
the dimensions that broke the tie:

- Macro-F1: **1.0000** (tied with B and C)
- p95 latency: **0.73 ms** (3× faster than B, 34× faster than C)
- Disk: **0.72 MB** (3× smaller than B, 120× smaller than C)
- Calibrated probabilities: **native**, no wrapper
- Interpretable: **yes**, per-feature coefficients

The synthetic-data ceiling is the honest caveat: real text will be
harder, the four numbers will drop, and STANDARD ↔ NORM is where the
drop will concentrate. The architecture we ship — top-N alternatives,
calibrated confidence, mandatory human override, append-only
`/feedback` log, fixed-seed retraining — is built around that fact,
not in spite of it.
