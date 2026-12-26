"""Pydantic request and response models.

These models validate incoming payloads at the API boundary and automatically
generate interactive OpenAPI/Swagger documentation at /docs.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

GITHUB_USERNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")


def validate_github_username(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lstrip("@")
    if not cleaned:
        return None
    if not GITHUB_USERNAME_RE.match(cleaned):
        raise ValueError("Invalid GitHub username format.")
    return cleaned


class AnalyzeRequest(BaseModel):
    role_title: str = Field(default="Target Role", max_length=120)
    resume_text: str = Field(..., min_length=20, max_length=50_000)
    job_description: str = Field(..., min_length=20, max_length=50_000)
    github_username: str | None = Field(default=None, max_length=40)
    use_llm: bool = Field(default=True)

    @field_validator("role_title")
    @classmethod
    def clean_role_title(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "Target Role"

    @field_validator("github_username")
    @classmethod
    def clean_github_username(cls, value: str | None) -> str | None:
        return validate_github_username(value)


class CategoryScore(BaseModel):
    category: str
    matched: list[str]
    missing: list[str]
    score: float


class GitHubSkillProfile(BaseModel):
    username: str
    public_repos_scanned: int
    top_languages: list[str]
    topics: list[str]
    inferred_skills: list[str]
    cached: bool = False
    note: str | None = None


class AnalysisResponse(BaseModel):
    id: int
    role_title: str
    github_username: str | None
    match_score: float
    keyword_overlap_score: float
    skill_coverage_score: float
    mode: Literal["deterministic", "llm_enhanced"]
    matched_skills: list[str]
    missing_skills: list[str]
    github_verified_skills: list[str]
    bonus_skills: list[str]
    category_scores: list[CategoryScore]
    suggestions: list[str]
    llm_summary: str | None = None
    github_profile: GitHubSkillProfile | None = None
    created_at: str


class AnalysisSummary(BaseModel):
    id: int
    role_title: str
    github_username: str | None
    match_score: float
    mode: str
    matched_count: int
    missing_count: int
    created_at: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: Literal["ok", "error"]
    llm_configured: bool
    version: str
