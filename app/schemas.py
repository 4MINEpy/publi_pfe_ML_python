"""Pydantic v2 request / response schemas.

We validate at the API boundary only (length, types, allowed category
names). Inside the service we trust our own typed objects.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


MIN_TEXT_LEN = 20
MAX_TEXT_LEN = 50_000


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=MIN_TEXT_LEN, max_length=MAX_TEXT_LEN)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("text")
    @classmethod
    def _strip_and_validate(cls, v: str) -> str:
        v = v.strip()
        if len(v) < MIN_TEXT_LEN:
            raise ValueError(
                f"text must contain at least {MIN_TEXT_LEN} non-whitespace chars",
            )
        return v


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: List[PredictRequest] = Field(..., min_length=1, max_length=128)


class Alternative(BaseModel):
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    predicted_category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    alternatives: List[Alternative]
    model_version: str
    # Always true by design — the admin is the final decision-maker.
    # Sent on every response so the Spring Boot UI never forgets it.
    human_override_required: bool = True


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]


class CategoryOut(BaseModel):
    name: str
    label: str
    description: str
    aliases: List[str] = []


class CategoriesResponse(BaseModel):
    version: str
    categories: List[CategoryOut]


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str
    categories_version: str


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=MIN_TEXT_LEN, max_length=MAX_TEXT_LEN)
    predicted_category: str
    chosen_category: str
    admin_id: str = Field(..., min_length=1, max_length=128)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class FeedbackResponse(BaseModel):
    stored: bool
    feedback_id: str
