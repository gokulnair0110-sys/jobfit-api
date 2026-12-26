"""Mocked HTTP tests for GitHub REST API client and optional LLM client."""

import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.github_client import GitHubNotFoundError, GitHubRateLimitError, GitHubSkillClient
from app.llm_client import generate_llm_enrichment


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        db_path=overrides.pop("db_path", None) or __import__("pathlib").Path("data/test.db"),
        github_api_base="https://api.github.com",
        github_token="",
        github_cache_ttl_seconds=300,
        http_timeout_seconds=5.0,
        max_upload_bytes=5 * 1024 * 1024,
        max_pdf_pages=20,
        llm_provider="",
        llm_api_key="",
        llm_model="gpt-4o-mini",
        llm_base_url="https://api.openai.com/v1",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_github_client_parses_repos_skips_forks_and_caches():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == "/users/octocat/repos"
        return httpx.Response(
            200,
            json=[
                {"name": "api", "fork": False, "language": "Python", "topics": ["fastapi", "docker"]},
                {"name": "forked", "fork": True, "language": "Ruby", "topics": ["rails"]},
            ],
        )

    client = GitHubSkillClient(_make_settings(), transport=httpx.MockTransport(handler))
    first = asyncio.run(client.fetch_skill_profile("octocat"))
    second = asyncio.run(client.fetch_skill_profile("OctoCat"))

    assert calls == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["public_repos_scanned"] == 1
    assert "Python" in first["inferred_skills"]
    assert "FastAPI" in first["inferred_skills"]
    assert "Ruby" not in first["inferred_skills"]


def test_github_client_retries_on_500_then_succeeds():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"message": "temporary outage"})
        return httpx.Response(
            200,
            json=[{"name": "cli", "fork": False, "language": "Python", "topics": ["pytest"]}],
        )

    client = GitHubSkillClient(_make_settings(), transport=httpx.MockTransport(handler))
    profile = asyncio.run(client.fetch_skill_profile("devuser"))

    assert attempts == 2
    assert "Pytest" in profile["inferred_skills"]


def test_github_client_raises_not_found_and_rate_limit():
    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"X-RateLimit-Remaining": "0", "Retry-After": "120"},
            json={"message": "rate limit exceeded"},
        )

    c1 = GitHubSkillClient(_make_settings(), transport=httpx.MockTransport(not_found))
    with pytest.raises(GitHubNotFoundError):
        asyncio.run(c1.fetch_skill_profile("missing-user"))

    c2 = GitHubSkillClient(_make_settings(), transport=httpx.MockTransport(rate_limited))
    with pytest.raises(GitHubRateLimitError):
        asyncio.run(c2.fetch_skill_profile("busy-user"))


def test_llm_client_validates_openai_json_and_falls_back_on_bad_output():
    settings = _make_settings(llm_provider="openai", llm_api_key="test-key")

    def valid_handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(
            {
                "summary": "Strong backend fit with Python and FastAPI.",
                "suggestions": ["Highlight Docker deployment experience clearly."],
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    result = asyncio.run(
        generate_llm_enrichment(
            settings=settings,
            role_title="Backend Engineer",
            matched_skills=["Python", "FastAPI"],
            missing_skills=["Redis"],
            resume_text="Built FastAPI services in Python with SQLite.",
            jd_text="Need Python, FastAPI, and Redis experience.",
            transport=httpx.MockTransport(valid_handler),
        )
    )
    assert result is not None
    assert "FastAPI" in result.summary

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    fallback = asyncio.run(
        generate_llm_enrichment(
            settings=settings,
            role_title="Backend Engineer",
            matched_skills=["Python"],
            missing_skills=["Redis"],
            resume_text="Built FastAPI services in Python.",
            jd_text="Need Python and Redis experience.",
            transport=httpx.MockTransport(bad_json_handler),
        )
    )
    assert fallback is None
