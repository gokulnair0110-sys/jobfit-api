"""FastAPI entrypoint for JobFit API.

Serves both the documented REST API (/api/*, /docs) and a clean single-page
demo UI (/) with zero frontend build step required.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import analyze_resume_vs_jd
from app.config import APP_VERSION, Settings, get_settings
from app.db import check_db_health, delete_analysis, get_analysis, init_db, list_analyses, save_analysis
from app.github_client import (
    GitHubAPIError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubSkillClient,
)
from app.llm_client import generate_llm_enrichment
from app.pdf_reader import extract_resume_text
from app.schemas import (
    AnalysisResponse,
    AnalysisSummary,
    AnalyzeRequest,
    GitHubSkillProfile,
    HealthResponse,
    validate_github_username,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db(settings.db_path)
    app.state.github_client = GitHubSkillClient(settings)
    logger.info("JobFit API v%s started (db=%s, llm_configured=%s)", APP_VERSION, settings.db_path, settings.llm_configured)
    yield


app = FastAPI(
    title="JobFit API",
    description=(
        "Resume-to-Job-Description skill gap analyzer with live GitHub REST API "
        "enrichment, SQLite history, and optional LLM feedback with graceful fallback."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_github_client() -> GitHubSkillClient:
    return app.state.github_client


@app.exception_handler(GitHubNotFoundError)
async def handle_github_not_found(_, exc: GitHubNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(GitHubRateLimitError)
async def handle_github_rate_limit(_, exc: GitHubRateLimitError):
    return JSONResponse(status_code=429, content={"detail": str(exc)})


@app.exception_handler(GitHubAPIError)
async def handle_github_error(_, exc: GitHubAPIError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    db_ok = check_db_health(settings.db_path)
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database="ok" if db_ok else "error",
        llm_configured=settings.llm_configured,
        version=APP_VERSION,
    )


async def _run_analysis_pipeline(
    role_title: str,
    resume_text: str,
    job_description: str,
    github_username: str | None,
    use_llm: bool,
    settings: Settings,
    github_client: GitHubSkillClient,
) -> dict:
    github_profile: dict | None = None
    inferred_skills: list[str] = []

    if github_username:
        github_profile = await github_client.fetch_skill_profile(github_username)
        inferred_skills = github_profile["inferred_skills"]

    result = analyze_resume_vs_jd(
        resume_text=resume_text,
        jd_text=job_description,
        github_inferred_skills=inferred_skills,
    )

    mode = "deterministic"
    llm_summary = None
    if use_llm and settings.llm_configured:
        enrichment = await generate_llm_enrichment(
            settings=settings,
            role_title=role_title,
            matched_skills=result["matched_skills"],
            missing_skills=result["missing_skills"],
            resume_text=resume_text,
            jd_text=job_description,
        )
        if enrichment is not None:
            mode = "llm_enhanced"
            llm_summary = enrichment.summary
            result["suggestions"] = enrichment.suggestions

    payload = {
        "role_title": role_title,
        "github_username": github_username,
        **result,
        "mode": mode,
        "llm_summary": llm_summary,
        "github_profile": github_profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return save_analysis(settings.db_path, payload, resume_text, job_description)


@app.post("/api/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze(
    body: AnalyzeRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    github_client: Annotated[GitHubSkillClient, Depends(get_github_client)],
) -> dict:
    return await _run_analysis_pipeline(
        role_title=body.role_title,
        resume_text=body.resume_text,
        job_description=body.job_description,
        github_username=body.github_username,
        use_llm=body.use_llm,
        settings=settings,
        github_client=github_client,
    )


@app.post("/api/analyze/upload", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze_upload(
    settings: Annotated[Settings, Depends(get_settings)],
    github_client: Annotated[GitHubSkillClient, Depends(get_github_client)],
    resume_file: UploadFile = File(...),
    job_description: str = Form(..., min_length=20, max_length=50_000),
    role_title: str = Form(default="Target Role", max_length=120),
    github_username: str | None = Form(default=None, max_length=40),
    use_llm: bool = Form(default=True),
) -> dict:
    try:
        cleaned_gh = validate_github_username(github_username)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    content = await resume_file.read(settings.max_upload_bytes + 1)
    try:
        resume_text = extract_resume_text(
            filename=resume_file.filename or "resume.txt",
            content=content,
            max_bytes=settings.max_upload_bytes,
            max_pdf_pages=settings.max_pdf_pages,
        )
    except OverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    return await _run_analysis_pipeline(
        role_title=role_title.strip() or "Target Role",
        resume_text=resume_text,
        job_description=job_description,
        github_username=cleaned_gh,
        use_llm=use_llm,
        settings=settings,
        github_client=github_client,
    )


@app.get("/api/github/{username}/skills", response_model=GitHubSkillProfile, tags=["GitHub"])
async def lookup_github_skills(
    username: str,
    github_client: Annotated[GitHubSkillClient, Depends(get_github_client)],
) -> dict:
    try:
        cleaned = validate_github_username(username)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not cleaned:
        raise HTTPException(status_code=422, detail="GitHub username is required.")
    return await github_client.fetch_skill_profile(cleaned)


@app.get("/api/analyses", response_model=list[AnalysisSummary], tags=["History"])
async def get_recent_analyses(
    settings: Annotated[Settings, Depends(get_settings)],
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict]:
    return list_analyses(settings.db_path, limit=limit)


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResponse, tags=["History"])
async def get_single_analysis(
    analysis_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    record = get_analysis(settings.db_path, analysis_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Analysis {analysis_id} not found.")
    return record


@app.delete("/api/analyses/{analysis_id}", status_code=204, tags=["History"])
async def remove_analysis(
    analysis_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    deleted = delete_analysis(settings.db_path, analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Analysis {analysis_id} not found.")
