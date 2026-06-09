"""FastAPI document-type classification service.

Endpoints
---------
GET  /health        — liveness probe + model + version info.
GET  /categories    — dynamic category list (from categories.yaml).
POST /predict       — single chunk classification.
POST /predict/batch — multiple chunks in one request.
POST /feedback      — admin override capture for future retraining.

All POST endpoints require ``X-API-Key`` (value in ``.env``).
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader

from app import __version__
from app.config import CategoryCatalog, Settings, get_settings, load_catalog
from app.inference import Classifier
from app.logging_config import configure_logging
from app.schemas import (
    Alternative,
    BatchPredictRequest,
    BatchPredictResponse,
    CategoriesResponse,
    CategoryOut,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


logger = logging.getLogger("doc_classifier")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model and category catalog ONCE at startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    catalog = load_catalog(settings.categories_path)
    classifier = Classifier(
        model_path=settings.model_path,
        catalog=catalog,
        version=settings.model_version,
    )
    try:
        classifier.load()
        logger.info(
            "service ready",
            extra={"model": classifier.model_name, "version": settings.model_version},
        )
    except Exception as e:
        # Any load failure (missing file, corrupt pickle, mismatched API)
        # leaves the service in a "degraded" state — /health returns 503
        # and /predict surfaces 503. An admin can ship a fresh artefact
        # and restart without a crash loop in front of them.
        logger.error("model not loaded at startup: %s", e)
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.classifier = classifier
    settings.feedback_log_path.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Document Type Classifier",
    version=__version__,
    description=(
        "Predicts the TYPE of a document chunk "
        "(PAST_STUDY / STANDARD / NORM / BEST_PRACTICE). "
        "Suggestion only — the admin is always the final decision-maker."
    ),
    lifespan=lifespan,
)


# CORS is configured from ALLOWED_ORIGINS in .env so Spring Boot's origin
# is the only thing allowed in production.
@app.on_event("startup")
def _configure_cors() -> None:
    settings = get_settings()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

def get_classifier(request: Request) -> Classifier:
    classifier: Classifier = request.app.state.classifier
    if not classifier.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model is not loaded; ship a model artefact and restart",
        )
    return classifier


def get_catalog(request: Request) -> CategoryCatalog:
    return request.app.state.catalog


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(
    api_key: Optional[str] = Depends(api_key_header),
    settings: Settings = Depends(get_settings_dep),
) -> None:
    if api_key is None or api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid X-API-Key header",
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    catalog: CategoryCatalog = Depends(get_catalog),
) -> HealthResponse:
    classifier: Classifier = request.app.state.classifier
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="ok" if classifier.is_loaded else "degraded",
        model=classifier.model_name,
        version=settings.model_version,
        categories_version=catalog.version,
    )


@app.get("/categories", response_model=CategoriesResponse)
def categories(catalog: CategoryCatalog = Depends(get_catalog)) -> CategoriesResponse:
    return CategoriesResponse(
        version=catalog.version,
        categories=[
            CategoryOut(name=c.name, label=c.label,
                        description=c.description, aliases=c.aliases)
            for c in catalog.categories
        ],
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(require_api_key)],
)
def predict(
    body: PredictRequest,
    classifier: Classifier = Depends(get_classifier),
    settings: Settings = Depends(get_settings_dep),
) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        top_label, top_prob, alts = classifier.predict_top_k(body.text, k=body.top_k)
    except Exception as exc:  # pragma: no cover — never crash on weird input
        logger.exception("prediction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="prediction failed",
        ) from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "predict",
        extra={
            "predicted": top_label, "confidence": round(top_prob, 4),
            "latency_ms": round(latency_ms, 2), "top_k": body.top_k,
            "text_len": len(body.text),
        },
    )
    return PredictResponse(
        predicted_category=top_label,
        confidence=top_prob,
        alternatives=[Alternative(category=c, confidence=p) for c, p in alts],
        model_version=settings.model_version,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    dependencies=[Depends(require_api_key)],
)
def predict_batch(
    body: BatchPredictRequest,
    classifier: Classifier = Depends(get_classifier),
    settings: Settings = Depends(get_settings_dep),
) -> BatchPredictResponse:
    texts = [item.text for item in body.items]
    k = max(item.top_k for item in body.items)
    preds = classifier.predict_batch(texts, k=k)
    out = []
    for (item, (top_label, top_prob, alts)) in zip(body.items, preds):
        alts = alts[: item.top_k - 1]
        out.append(PredictResponse(
            predicted_category=top_label,
            confidence=top_prob,
            alternatives=[Alternative(category=c, confidence=p) for c, p in alts],
            model_version=settings.model_version,
        ))
    return BatchPredictResponse(predictions=out)


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    dependencies=[Depends(require_api_key)],
)
def feedback(
    body: FeedbackRequest,
    catalog: CategoryCatalog = Depends(get_catalog),
    settings: Settings = Depends(get_settings_dep),
) -> FeedbackResponse:
    # Validate that both categories are known (alias-aware).
    if catalog.get(body.predicted_category) is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"unknown predicted_category: {body.predicted_category}",
        )
    if catalog.get(body.chosen_category) is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"unknown chosen_category: {body.chosen_category}",
        )

    feedback_id = str(uuid.uuid4())
    record = {
        "feedback_id": feedback_id,
        "ts": time.time(),
        "admin_id": body.admin_id,
        "predicted_category": body.predicted_category,
        "chosen_category": body.chosen_category,
        "confidence": body.confidence,
        "text": body.text,
    }
    # Append-only JSONL so retraining can stream the file later.
    with open(settings.feedback_log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(
        "feedback stored",
        extra={
            "feedback_id": feedback_id,
            "agree": body.predicted_category == body.chosen_category,
        },
    )
    return FeedbackResponse(stored=True, feedback_id=feedback_id)


@app.exception_handler(Exception)
async def _last_resort(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
    logger.exception("unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "internal server error"},
    )
