# API contract — Spring Boot integration guide

Base URL (local): `http://localhost:8000`
All POST endpoints require header **`X-API-Key: <value>`** (read from `.env`).

> **Design rule.** The API only *suggests*. Every `/predict` response carries
> `human_override_required: true` so the admin UI must always show the
> suggestion as overridable. The Spring Boot side captures the admin's final
> choice with `/feedback`.

---

## `GET /health`

Liveness / readiness probe. Returns `200` regardless of model state so
Kubernetes can distinguish a *running but degraded* service from a *down*
one.

```json
{
  "status": "ok",
  "model": "Pipeline",
  "version": "v1.0.0",
  "categories_version": "1.0.0"
}
```

- `status == "ok"` → model is loaded and ready to serve.
- `status == "degraded"` → service is up but no model is loaded; `/predict`
  will return `503`.

---

## `GET /categories`

Returns the **dynamic** category catalog. The Spring Boot team can edit
`app/categories.yaml` to add / rename categories without touching code or
restarting (the next call re-reads the file).

```json
{
  "version": "1.0.0",
  "categories": [
    {
      "name": "PAST_STUDY",
      "label": "Past Study",
      "description": "Academic papers, case studies, ...",
      "aliases": ["paper", "research", "case_study", "study"]
    },
    ...
  ]
}
```

Use this endpoint to populate the admin UI's dropdown so the list stays in
sync with the model.

---

## `POST /predict`

Classifies a single document chunk.

**Request**
```json
{
  "text": "Article 5. The competent authority shall ...",
  "top_k": 3
}
```

| Field   | Type | Constraint                        |
|---------|------|-----------------------------------|
| `text`  | str  | 20–50,000 chars (stripped length) |
| `top_k` | int  | 1–10, default `3`                 |

**Response**
```json
{
  "predicted_category": "NORM",
  "confidence": 0.87,
  "alternatives": [
    {"category": "STANDARD",      "confidence": 0.09},
    {"category": "BEST_PRACTICE", "confidence": 0.03}
  ],
  "model_version": "v1.0.0",
  "human_override_required": true
}
```

`confidence` is a real calibrated probability (the underlying model exposes
`predict_proba`; argmax-only models are rejected at load time).

**Errors**

| Status | When                                                  |
|--------|--------------------------------------------------------|
| `401`  | Missing / wrong `X-API-Key`                            |
| `422`  | Text too short, too long, or extra fields              |
| `503`  | Model not loaded (artefact missing on disk)            |
| `500`  | Unhandled error during inference (logged)              |

---

## `POST /predict/batch`

Classify up to 128 chunks in one request — useful when Spring Boot has just
finished chunking a document and wants to classify every chunk at once.

**Request**
```json
{
  "items": [
    {"text": "...", "top_k": 3},
    {"text": "...", "top_k": 3}
  ]
}
```

**Response**
```json
{
  "predictions": [
    { ...same shape as /predict... },
    ...
  ]
}
```

---

## `POST /feedback`

Records the admin's final choice for future retraining. Each call appends
one JSON line to `FEEDBACK_LOG_PATH`.

**Request**
```json
{
  "text": "Article 5. ...",
  "predicted_category": "NORM",
  "chosen_category": "STANDARD",
  "admin_id": "user-1234",
  "confidence": 0.87
}
```

`predicted_category` and `chosen_category` accept both canonical names
(e.g. `NORM`) and aliases (e.g. `regulation`) as defined in
`categories.yaml`.

**Response**
```json
{ "stored": true, "feedback_id": "9c1f-..." }
```

---

## Spring Boot client snippet (WebClient)

```java
@Configuration
public class ClassifierConfig {
    @Bean
    public WebClient classifierClient(
            @Value("${classifier.base-url}") String baseUrl,
            @Value("${classifier.api-key}") String apiKey) {
        return WebClient.builder()
            .baseUrl(baseUrl)
            .defaultHeader("X-API-Key", apiKey)
            .defaultHeader(HttpHeaders.CONTENT_TYPE, MediaType.APPLICATION_JSON_VALUE)
            .build();
    }
}

public record PredictRequest(String text, Integer top_k) {}
public record Alternative(String category, Double confidence) {}
public record PredictResponse(
        String predicted_category,
        Double confidence,
        List<Alternative> alternatives,
        String model_version,
        Boolean human_override_required) {}

@Service
@RequiredArgsConstructor
public class DocumentCategoryService {
    private final WebClient classifierClient;

    public PredictResponse predict(String chunk) {
        return classifierClient.post()
            .uri("/predict")
            .bodyValue(new PredictRequest(chunk, 3))
            .retrieve()
            .onStatus(HttpStatusCode::is4xxClientError, r ->
                r.bodyToMono(String.class)
                 .map(b -> new IllegalArgumentException("bad request: " + b)))
            .onStatus(HttpStatusCode::is5xxServerError, r ->
                Mono.error(new IllegalStateException("classifier unavailable")))
            .bodyToMono(PredictResponse.class)
            .timeout(Duration.ofSeconds(2))
            .block();
    }

    public void recordOverride(String text, String predicted, String chosen, String adminId) {
        classifierClient.post()
            .uri("/feedback")
            .bodyValue(Map.of(
                "text", text,
                "predicted_category", predicted,
                "chosen_category", chosen,
                "admin_id", adminId))
            .retrieve()
            .toBodilessEntity()
            .subscribe(); // fire-and-forget
    }
}
```

`application.yml`:
```yaml
classifier:
  base-url: http://localhost:8000
  api-key: ${CLASSIFIER_API_KEY}
```

---

## Curl examples

```bash
# Health
curl -s http://localhost:8000/health

# Categories
curl -s http://localhost:8000/categories | jq

# Predict
curl -s -X POST http://localhost:8000/predict \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"Article 5. The competent authority shall publish guidelines on data governance.","top_k":3}' | jq

# Feedback
curl -s -X POST http://localhost:8000/feedback \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text":"...","predicted_category":"NORM","chosen_category":"STANDARD","admin_id":"alice"}' | jq
```
