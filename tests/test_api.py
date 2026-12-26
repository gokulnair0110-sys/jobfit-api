"""Integration tests for FastAPI routes, SQLite CRUD, upload validation, and GitHub lookup."""

import httpx
from fastapi.testclient import TestClient

from app.config import get_settings
from app.db import init_db
from app.github_client import GitHubSkillClient
from app.main import app, get_github_client


def _setup_client(tmp_path, monkeypatch, transport=None):
    db_file = tmp_path / "jobfit_test.db"
    monkeypatch.setenv("JOBFIT_DB_PATH", str(db_file))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    init_db(db_file)

    settings = get_settings()
    mock_gh = GitHubSkillClient(settings, transport=transport)
    app.dependency_overrides[get_github_client] = lambda: mock_gh
    return TestClient(app)


def test_health_and_ui_routes(tmp_path, monkeypatch):
    try:
        with _setup_client(tmp_path, monkeypatch) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["database"] == "ok"

            ui = client.get("/")
            assert ui.status_code == 200
            assert "JobFit API" in ui.text
    finally:
        app.dependency_overrides.clear()


def test_analyze_crud_flow_with_github_enrichment(tmp_path, monkeypatch):
    def gh_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[{"name": "infra", "fork": False, "language": "Python", "topics": ["docker", "github-actions"]}],
        )

    try:
        with _setup_client(tmp_path, monkeypatch, transport=httpx.MockTransport(gh_handler)) as client:
            create_res = client.post(
                "/api/analyze",
                json={
                    "role_title": "Python Backend Engineer",
                    "resume_text": "Experienced with Python, FastAPI, Pydantic, SQLite, and Pytest testing.",
                    "job_description": "Seeking Python, FastAPI, Docker, GitHub Actions, and PostgreSQL.",
                    "github_username": "sampledev",
                },
            )
            assert create_res.status_code == 200
            created = create_res.json()
            analysis_id = created["id"]

            assert created["mode"] == "deterministic"
            assert "Docker" in created["github_verified_skills"]
            assert "GitHub Actions" in created["github_verified_skills"]
            assert created["missing_skills"] == ["PostgreSQL"]

            list_res = client.get("/api/analyses")
            assert list_res.status_code == 200
            assert len(list_res.json()) == 1

            get_res = client.get(f"/api/analyses/{analysis_id}")
            assert get_res.status_code == 200
            assert get_res.json()["id"] == analysis_id

            del_res = client.delete(f"/api/analyses/{analysis_id}")
            assert del_res.status_code == 204

            missing_res = client.get(f"/api/analyses/{analysis_id}")
            assert missing_res.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_upload_txt_and_reject_bad_extension(tmp_path, monkeypatch):
    try:
        with _setup_client(tmp_path, monkeypatch) as client:
            ok_res = client.post(
                "/api/analyze/upload",
                files={"resume_file": ("resume.txt", b"Python engineer with FastAPI, SQLite, and Pytest skills.")},
                data={
                    "role_title": "API Engineer",
                    "job_description": "Looking for Python, FastAPI, and REST API engineering skills.",
                },
            )
            assert ok_res.status_code == 200
            assert "FastAPI" in ok_res.json()["matched_skills"]

            bad_res = client.post(
                "/api/analyze/upload",
                files={"resume_file": ("resume.exe", b"binary content")},
                data={"job_description": "Looking for Python, FastAPI, and REST API engineering skills."},
            )
            assert bad_res.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_github_not_found_returns_404(tmp_path, monkeypatch):
    def gh_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    try:
        with _setup_client(tmp_path, monkeypatch, transport=httpx.MockTransport(gh_handler)) as client:
            res = client.get("/api/github/nobody-here/skills")
            assert res.status_code == 404
    finally:
        app.dependency_overrides.clear()
