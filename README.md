# JobFit API

[![CI](https://github.com/gokulnair0110-sys/jobfit-api/actions/workflows/ci.yml/badge.svg)](https://github.com/gokulnair0110-sys/jobfit-api/actions/workflows/ci.yml)

A Python **FastAPI** web app and REST API that compares a resume (`.pdf`, `.txt`, or pasted text) against a job description, highlights matched vs. missing skills across 6 engineering categories, optionally verifies skills from **public GitHub repositories** via the GitHub REST API, stores analysis history in **SQLite**, and supports **optional LLM feedback** (OpenAI-compatible or Gemini) with graceful deterministic fallback.

Runs out of the box with **zero paid API keys required**.

![JobFit API Demo UI](docs/demo.png)

## Architecture

```mermaid
flowchart LR
    UI["Browser Demo UI / Swagger Docs"] --> API["FastAPI (app/main.py)"]
    API --> PDF["PDF/TXT Extractor"]
    API --> ENG["Deterministic Analyzer\n(Taxonomy + Cosine Overlap)"]
    API --> GH["GitHub REST API Client\n(httpx + Retries + TTL Cache)"]
    API --> LLM["Optional LLM Client\n(OpenAI-Compatible / Gemini)"]
    API --> DB["SQLite History\n(Parameterized SQL)"]
```

## Key Features

- **Skill Gap & Scoring Engine** — Taxonomy-based skill detection with regex alias handling (e.g., `k8s` → `Kubernetes`, `postgres` → `PostgreSQL`, avoids false positives like `Java` inside `JavaScript` or bare verb `go`), plus term-frequency cosine keyword overlap.
- **Live GitHub API Integration** — `GET /api/github/{username}/skills` fetches public non-fork repos via `httpx.AsyncClient` with retry/backoff on transient `5xx` errors, explicit rate-limit handling (`403`/`429`), and an in-memory TTL cache.
- **Optional LLM Enrichment** — Plug in an OpenAI-compatible key (OpenAI, Groq, OpenRouter, Ollama) or Gemini key via `.env`. Output is validated strictly with Pydantic; timeouts or malformed JSON automatically fall back to deterministic mode.
- **Privacy-Conscious Persistence** — Stores summaries and 240-char previews in SQLite instead of raw full resumes.
- **Safe File Uploads** — Supports `.pdf`, `.txt`, and `.md` with extension checks, 5 MB cap, and page limit.
- **Built-in Demo UI** — Single-page dark-mode interface served at `/` (no Node build step) plus automatic Swagger docs at `/docs`.
- **Tested & CI-Ready** — `pytest` unit/integration tests using mocked HTTP transports (`httpx.MockTransport`), `Dockerfile`, and GitHub Actions workflow.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Single-page demo UI |
| `GET` | `/docs` | Interactive OpenAPI / Swagger docs |
| `GET` | `/health` | Health check (verifies SQLite + LLM config status) |
| `POST` | `/api/analyze` | Analyze pasted resume text vs. job description |
| `POST` | `/api/analyze/upload` | Upload `.pdf`/`.txt`/`.md` resume and analyze |
| `GET` | `/api/github/{username}/skills` | Infer languages & skills from public GitHub repos |
| `GET` | `/api/analyses` | List recent saved analyses |
| `GET` | `/api/analyses/{id}` | Retrieve one saved analysis |
| `DELETE` | `/api/analyses/{id}` | Delete a saved analysis |

## Quick Start

```bash
git clone https://github.com/gokulnair0110-sys/jobfit-api.git
cd jobfit-api
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the UI, or `http://127.0.0.1:8000/docs` for Swagger.

### Optional Environment Variables

Copy `.env.example` to `.env` (or export variables in your shell):

- `GITHUB_TOKEN` — Raises GitHub REST API rate limit from 60/hr to 5,000/hr.
- `LLM_PROVIDER` — `openai` or `gemini`.
- `LLM_API_KEY` — Enables AI-written summaries and suggestions.
- `LLM_BASE_URL` — Override for OpenAI-compatible endpoints (e.g., Groq, OpenRouter, Ollama).

## Running Tests

```bash
python -m pytest -v
```

## Docker

```bash
docker build -t jobfit-api .
docker run -p 8000:8000 jobfit-api
```

## Sample Response (`POST /api/analyze`)

```json
{
  "id": 1,
  "role_title": "Python Backend Engineer",
  "match_score": 71.4,
  "keyword_overlap_score": 45.6,
  "skill_coverage_score": 80.0,
  "mode": "deterministic",
  "matched_skills": ["FastAPI", "GitHub Actions", "Pytest", "Python", "SQLite"],
  "missing_skills": ["AWS", "Docker", "PostgreSQL"],
  "github_verified_skills": ["Docker"],
  "suggestions": [
    "Address top JD gaps explicitly (only if you have genuine hands-on work): AWS, Docker, PostgreSQL."
  ]
}
```
