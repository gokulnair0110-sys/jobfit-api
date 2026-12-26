"""SQLite persistence layer using parameterized queries.

Only short text previews of resumes and job descriptions are stored by default
to minimize sensitive personal data (PII) persisted on disk.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role_title TEXT NOT NULL,
    github_username TEXT,
    match_score REAL NOT NULL,
    keyword_overlap_score REAL NOT NULL,
    skill_coverage_score REAL NOT NULL,
    mode TEXT NOT NULL,
    matched_skills_json TEXT NOT NULL,
    missing_skills_json TEXT NOT NULL,
    github_verified_skills_json TEXT NOT NULL,
    bonus_skills_json TEXT NOT NULL,
    category_scores_json TEXT NOT NULL,
    suggestions_json TEXT NOT NULL,
    llm_summary TEXT,
    github_profile_json TEXT,
    resume_preview TEXT NOT NULL,
    jd_preview TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Create the database file and schema if they do not exist."""
    with closing(_connect(db_path)) as conn:
        conn.execute(SCHEMA_SQL)
        conn.commit()


def check_db_health(db_path: Path) -> bool:
    """Run a lightweight query to confirm SQLite connectivity."""
    try:
        with closing(_connect(db_path)) as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except sqlite3.Error:
        return False


def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "role_title": row["role_title"],
        "github_username": row["github_username"],
        "match_score": row["match_score"],
        "keyword_overlap_score": row["keyword_overlap_score"],
        "skill_coverage_score": row["skill_coverage_score"],
        "mode": row["mode"],
        "matched_skills": json.loads(row["matched_skills_json"]),
        "missing_skills": json.loads(row["missing_skills_json"]),
        "github_verified_skills": json.loads(row["github_verified_skills_json"]),
        "bonus_skills": json.loads(row["bonus_skills_json"]),
        "category_scores": json.loads(row["category_scores_json"]),
        "suggestions": json.loads(row["suggestions_json"]),
        "llm_summary": row["llm_summary"],
        "github_profile": json.loads(row["github_profile_json"]) if row["github_profile_json"] else None,
        "created_at": row["created_at"],
    }


def save_analysis(
    db_path: Path,
    payload: dict[str, Any],
    resume_text: str,
    jd_text: str,
) -> dict[str, Any]:
    """Insert an analysis result and return the persisted record with its ID."""
    resume_preview = " ".join(resume_text.split())[:240]
    jd_preview = " ".join(jd_text.split())[:240]

    with closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                role_title, github_username, match_score, keyword_overlap_score,
                skill_coverage_score, mode, matched_skills_json, missing_skills_json,
                github_verified_skills_json, bonus_skills_json, category_scores_json,
                suggestions_json, llm_summary, github_profile_json,
                resume_preview, jd_preview, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["role_title"],
                payload["github_username"],
                payload["match_score"],
                payload["keyword_overlap_score"],
                payload["skill_coverage_score"],
                payload["mode"],
                json.dumps(payload["matched_skills"]),
                json.dumps(payload["missing_skills"]),
                json.dumps(payload["github_verified_skills"]),
                json.dumps(payload["bonus_skills"]),
                json.dumps(payload["category_scores"]),
                json.dumps(payload["suggestions"]),
                payload["llm_summary"],
                json.dumps(payload["github_profile"]) if payload["github_profile"] else None,
                resume_preview,
                jd_preview,
                payload["created_at"],
            ),
        )
        conn.commit()
        new_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (new_id,)).fetchone()
    return _row_to_record(row)


def list_analyses(db_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent analysis summaries."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, role_title, github_username, match_score, mode,
                   matched_skills_json, missing_skills_json, created_at
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "id": row["id"],
                "role_title": row["role_title"],
                "github_username": row["github_username"],
                "match_score": row["match_score"],
                "mode": row["mode"],
                "matched_count": len(json.loads(row["matched_skills_json"])),
                "missing_count": len(json.loads(row["missing_skills_json"])),
                "created_at": row["created_at"],
            }
        )
    return results


def get_analysis(db_path: Path, analysis_id: int) -> dict[str, Any] | None:
    """Fetch a single saved analysis by ID, or None if missing."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return _row_to_record(row) if row else None


def delete_analysis(db_path: Path, analysis_id: int) -> bool:
    """Delete an analysis by ID. Returns True if a row was removed."""
    with closing(_connect(db_path)) as conn:
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
        return cursor.rowcount > 0
