# JobFit API — Interview Walkthrough Guide

Read this once before your interview. It maps every design decision to questions interviewers actually ask.

## 30-Second Pitch

> "I built **JobFit API**, a FastAPI backend that compares a resume against a job description, identifies skill gaps by category, and optionally verifies skills from a candidate's public GitHub repos via the GitHub REST API. It works deterministically with zero paid keys, persists results to SQLite, and optionally plugs into OpenAI-compatible or Gemini APIs with Pydantic validation and graceful fallback."

## File-by-File Map

- `app/main.py` — FastAPI routes, dependency injection (`Depends`), exception handlers, and serves the static UI.
- `app/schemas.py` — Pydantic v2 request/response validation and GitHub username regex check.
- `app/analyzer.py` — Regex skill taxonomy + term-frequency cosine similarity scoring (`75%` skill coverage + `25%` keyword overlap).
- `app/github_client.py` — Async `httpx` REST client with retries/backoff on `5xx`/network errors, `403`/`429` rate-limit detection, and TTL caching.
- `app/llm_client.py` — Optional LLM call using JSON mode, prompt delimiter tags for untrusted input, Pydantic schema validation, and fallback on failure.
- `app/pdf_reader.py` — Safe `.pdf`/`.txt`/`.md` validation (file size, page limit, encrypted PDF check).
- `app/db.py` — Built-in `sqlite3` with parameterized queries (`?` placeholders) and short text previews to reduce PII stored.
- `tests/` — Unit tests + mocked HTTP transport tests (`httpx.MockTransport`) + FastAPI `TestClient` integration tests.

## Common Interview Questions & Crisp Answers

1. **Why not just send everything to an LLM?**
   - Deterministic scoring is reproducible, fast, free, and testable in CI without API keys. Using the LLM as an *optional enhancement* on top of verified skill extraction keeps core behavior reliable even during upstream outages.

2. **How do you handle external API failures or rate limits?**
   - In `github_client.py`, transient `5xx` and network errors retry with exponential backoff (`0.3s`, `0.6s`). `404` and rate-limit responses (`403` with `X-RateLimit-Remaining: 0` or `429`) fail fast with clean HTTP status codes instead of hammering GitHub. Responses are cached in memory for 5 minutes (TTL).

3. **How do you prevent SQL injection, XSS, and prompt injection?**
   - SQLite uses parameterized `?` placeholders everywhere (`db.py`).
   - The frontend renders all API text via `textContent` / `createElement`, never `innerHTML`.
   - The LLM prompt wraps resume/JD text inside `<resume>` / `<job_description>` tags and validates output JSON strictly with Pydantic.

4. **How did you test external API calls without hitting the real internet?**
   - Using `httpx.MockTransport` injected into `GitHubSkillClient` and `generate_llm_enrichment`, so tests deterministically verify `200`, `404`, `429`, `503 -> 200` retry recovery, caching, and invalid LLM JSON fallback.

5. **How would you scale this for production?**
   - Swap SQLite for PostgreSQL + SQLAlchemy/Alembic migrations, replace the in-memory dict cache with Redis so multiple workers share cached GitHub lookups, add auth + per-IP rate limiting, and move PDF parsing / LLM calls to a background queue for heavy traffic.

6. **How did you use AI coding tools on this project?**
   - Honest answer: used AI assistance to scaffold boilerplate, speed up skill-taxonomy drafting, and generate edge-case test ideas — then reviewed security boundaries (parameterized SQL, upload limits, regex false positives like `go` / `Java` vs `JavaScript`), refactored modular boundaries, and verified behavior with `pytest` and Swagger.
