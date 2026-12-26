"""Environment-driven application settings.

Reads configuration from environment variables so secrets are never hardcoded
and tests can override values cleanly with monkeypatch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

APP_VERSION = "1.0.0"


@dataclass(frozen=True)
class Settings:
    db_path: Path
    github_api_base: str
    github_token: str
    github_cache_ttl_seconds: int
    http_timeout_seconds: float
    max_upload_bytes: int
    max_pdf_pages: int
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_provider in {"openai", "gemini"} and self.llm_api_key)


def get_settings() -> Settings:
    """Build a Settings snapshot from the current process environment."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    default_model = "gemini-2.0-flash" if provider == "gemini" else "gpt-4o-mini"
    default_base_url = "https://api.openai.com/v1"

    return Settings(
        db_path=Path(os.getenv("JOBFIT_DB_PATH", "data/jobfit.db")),
        github_api_base=os.getenv("GITHUB_API_BASE", "https://api.github.com").rstrip("/"),
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        github_cache_ttl_seconds=int(os.getenv("GITHUB_CACHE_TTL_SECONDS", "300")),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "10.0")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))),
        max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "20")),
        llm_provider=provider,
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", default_model).strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", default_base_url).rstrip("/"),
    )
