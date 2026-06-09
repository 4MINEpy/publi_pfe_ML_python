"""Application configuration.

All settings are read from environment variables (or a `.env` file) via
Pydantic-Settings. Categories are loaded dynamically from
`categories.yaml` — never hardcoded.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATEGORIES_PATH = Path(__file__).resolve().parent / "categories.yaml"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "production.joblib"


class Settings(BaseSettings):
    """Runtime configuration loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    api_key: str = Field(default="change-me-in-production")
    model_path: Path = Field(default=DEFAULT_MODEL_PATH)
    categories_path: Path = Field(default=DEFAULT_CATEGORIES_PATH)
    log_level: str = Field(default="INFO")
    allowed_origins: str = Field(default="http://localhost:8080")
    feedback_log_path: Path = Field(
        default=PROJECT_ROOT / "data" / "processed" / "feedback.jsonl"
    )
    model_version: str = Field(default="v1.0.0")

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


class Category(BaseModel):
    """One document type. Loaded from `categories.yaml`."""

    name: str
    label: str
    description: str
    aliases: List[str] = Field(default_factory=list)


class CategoryCatalog(BaseModel):
    """The full dynamic catalog of categories."""

    version: str
    categories: List[Category]

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.categories]

    def get(self, name: str) -> Category | None:
        key = name.strip()
        for c in self.categories:
            if c.name.lower() == key.lower() or key.lower() in (
                a.lower() for a in c.aliases
            ):
                return c
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_catalog(path: Path | None = None) -> CategoryCatalog:
    """Read `categories.yaml` into a typed catalog.

    The catalog is reloaded each call so admins can edit the file at
    runtime without restarting (the FastAPI service still caches it once
    per request lifecycle for hot paths).
    """
    p = path or get_settings().categories_path
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return CategoryCatalog(**raw)
