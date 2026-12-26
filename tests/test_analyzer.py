"""Unit tests for deterministic skill extraction and scoring."""

from app.analyzer import analyze_resume_vs_jd, cosine_keyword_similarity, extract_skills, map_github_terms_to_skills


def test_extract_skills_handles_aliases_and_avoids_false_positives():
    text = "I want to go home and read books. Built RESTful APIs in Python with Postgres, k8s, and CI/CD."
    skills = extract_skills(text)

    assert "Python" in skills
    assert "PostgreSQL" in skills
    assert "Kubernetes" in skills
    assert "CI/CD" in skills
    assert "REST API" in skills
    # Plain verb "go" must NOT trigger the Go language.
    assert "Go" not in skills


def test_java_does_not_match_javascript():
    skills = extract_skills("Strong JavaScript and TypeScript frontend experience.")
    assert "JavaScript" in skills
    assert "TypeScript" in skills
    assert "Java" not in skills


def test_github_actions_does_not_double_count_github():
    skills = extract_skills("Automated CI pipelines using GitHub Actions.")
    assert "GitHub Actions" in skills
    assert "GitHub" not in skills


def test_map_github_terms_maps_languages_and_topics():
    inferred = map_github_terms_to_skills(["Python", "Go", "Dockerfile", "fastapi", "rest-api"])
    assert {"Python", "Go", "Docker", "FastAPI", "REST API"}.issubset(set(inferred))


def test_analyze_resume_vs_jd_scores_and_github_verification():
    resume = "Python developer experienced with FastAPI, SQLite, Pytest, and Git."
    jd = "Looking for Python, FastAPI, Docker, PostgreSQL, and Pytest experience."

    result = analyze_resume_vs_jd(
        resume_text=resume,
        jd_text=jd,
        github_inferred_skills=["Docker", "Redis"],
    )

    assert "Python" in result["matched_skills"]
    assert "Docker" in result["matched_skills"]
    assert result["github_verified_skills"] == ["Docker"]
    assert result["missing_skills"] == ["PostgreSQL"]
    assert result["skill_coverage_score"] == 80.0
    assert 0.0 <= result["match_score"] <= 100.0
    assert result["category_scores"]
    assert any("PostgreSQL" in tip for tip in result["suggestions"])


def test_cosine_similarity_returns_zero_for_stopword_only_text():
    assert cosine_keyword_similarity("the and to for", "with from this that") == 0.0
