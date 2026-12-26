"""Async GitHub Public REST API client with retry, rate-limit handling, and TTL cache.

Calls /users/{username}/repos to infer real project languages and topics so
candidates can surface technical evidence from their public repositories.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter

import httpx

from app.analyzer import map_github_terms_to_skills
from app.config import Settings

logger = logging.getLogger(__name__)


class GitHubAPIError(Exception):
    """Base error for GitHub API failures."""


class GitHubNotFoundError(GitHubAPIError):
    """Raised when the requested GitHub username does not exist."""


class GitHubRateLimitError(GitHubAPIError):
    """Raised when GitHub returns 403/429 due to rate limiting."""


class GitHubSkillClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        # Simple in-memory TTL cache: username_lower -> (expires_monotonic, profile_dict)
        self._cache: dict[str, tuple[float, dict]] = {}

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "jobfit-api/1.0",
        }
        if self._settings.github_token:
            headers["Authorization"] = f"Bearer {self._settings.github_token}"
        return headers

    async def fetch_skill_profile(self, username: str) -> dict:
        cache_key = username.lower()
        now = time.monotonic()
        cached_entry = self._cache.get(cache_key)
        if cached_entry and cached_entry[0] > now:
            profile = dict(cached_entry[1])
            profile["cached"] = True
            return profile

        url = f"{self._settings.github_api_base}/users/{username}/repos"
        params = {"sort": "updated", "per_page": 30, "type": "owner"}
        repos = await self._get_json_with_retries(url, params, username)

        languages: Counter[str] = Counter()
        topics: Counter[str] = Counter()
        non_fork_repos = [repo for repo in repos if isinstance(repo, dict) and not repo.get("fork")]

        for repo in non_fork_repos:
            lang = repo.get("language")
            if isinstance(lang, str) and lang.strip():
                languages[lang.strip()] += 1
            for topic in repo.get("topics") or []:
                if isinstance(topic, str) and topic.strip():
                    topics[topic.strip()] += 1

        top_languages = [name for name, _ in languages.most_common(10)]
        top_topics = [name for name, _ in topics.most_common(15)]
        inferred_skills = map_github_terms_to_skills(top_languages + top_topics)

        note = None
        if not non_fork_repos:
            note = "No non-fork public repositories found for this user."

        profile = {
            "username": username,
            "public_repos_scanned": len(non_fork_repos),
            "top_languages": top_languages,
            "topics": top_topics,
            "inferred_skills": inferred_skills,
            "cached": False,
            "note": note,
        }

        if self._settings.github_cache_ttl_seconds > 0:
            self._cache[cache_key] = (
                now + self._settings.github_cache_ttl_seconds,
                dict(profile),
            )
        return profile

    async def _get_json_with_retries(
        self,
        url: str,
        params: dict[str, str | int],
        username: str,
    ) -> list:
        max_attempts = 3
        last_error: Exception | None = None

        async with httpx.AsyncClient(
            timeout=self._settings.http_timeout_seconds,
            headers=self._headers(),
            transport=self._transport,
        ) as client:
            for attempt in range(max_attempts):
                try:
                    response = await client.get(url, params=params)
                except httpx.RequestError as exc:
                    last_error = exc
                    logger.warning("GitHub request error (attempt %d/%d): %s", attempt + 1, max_attempts, exc)
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.3 * (2 ** attempt))
                        continue
                    raise GitHubAPIError(f"Unable to reach GitHub API: {exc}") from exc

                if response.status_code == 404:
                    raise GitHubNotFoundError(f"GitHub user '{username}' was not found.")

                if response.status_code in {403, 429}:
                    remaining = response.headers.get("X-RateLimit-Remaining")
                    if response.status_code == 429 or remaining == "0":
                        retry_after = response.headers.get("Retry-After", "60")
                        raise GitHubRateLimitError(
                            f"GitHub API rate limit reached. Try again in ~{retry_after}s or set GITHUB_TOKEN."
                        )
                    raise GitHubAPIError(f"GitHub API rejected request with HTTP {response.status_code}.")

                if response.status_code >= 500:
                    last_error = GitHubAPIError(f"GitHub API returned HTTP {response.status_code}.")
                    logger.warning("GitHub 5xx (attempt %d/%d): %d", attempt + 1, max_attempts, response.status_code)
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.3 * (2 ** attempt))
                        continue
                    raise last_error

                if response.status_code != 200:
                    raise GitHubAPIError(f"Unexpected GitHub API status: HTTP {response.status_code}.")

                data = response.json()
                if not isinstance(data, list):
                    raise GitHubAPIError("Unexpected payload shape from GitHub repos endpoint.")
                return data

        raise GitHubAPIError(f"GitHub API request failed: {last_error}")
