"""Deterministic skill extraction, matching, and scoring engine.

Runs completely offline with zero API keys required. External LLM enrichment
in llm_client.py builds on top of these verified results rather than replacing them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

# Skill taxonomy: category -> canonical skill -> list of alias patterns.
# Aliases avoid ambiguous single words like bare "go" or "r" so prose does not
# trigger false-positive skill matches.
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Languages": {
        "Python": [r"\bpython\b", r"\bpython3\b"],
        "JavaScript": [r"\bjavascript\b", r"\bes6\b", r"\bjs\b"],
        "TypeScript": [r"\btypescript\b", r"\bts\b"],
        "Java": [r"\bjava\b(?!script)"],
        "C++": [r"\bc\+\+\b", r"\bcpp\b"],
        "C#": [r"\bc#\b", r"\bcsharp\b"],
        "Go": [r"\bgolang\b", r"\bgo\s+programming\b", r"\bgo\s+api\b"],
        "Rust": [r"\brust\b", r"\brustlang\b"],
        "SQL": [r"\bsql\b"],
        "Bash": [r"\bbash\b", r"\bshell scripting\b"],
        "HTML": [r"\bhtml\b", r"\bhtml5\b"],
        "CSS": [r"\bcss\b", r"\bcss3\b"],
        "Kotlin": [r"\bkotlin\b"],
        "Swift": [r"\bswift\b"],
        "PHP": [r"\bphp\b"],
        "Ruby": [r"\bruby\b"],
        "R": [r"\br\s+programming\b", r"\brstudio\b"],
    },
    "Frameworks & Libraries": {
        "FastAPI": [r"\bfastapi\b", r"\bfast\s+api\b"],
        "Flask": [r"\bflask\b"],
        "Django": [r"\bdjango\b", r"\bdrf\b"],
        "Pydantic": [r"\bpydantic\b"],
        "SQLAlchemy": [r"\bsqlalchemy\b"],
        "React": [r"\breact\b", r"\breact\.?js\b"],
        "Next.js": [r"\bnext\.?js\b", r"\bnextjs\b"],
        "Node.js": [r"\bnode\.?js\b", r"\bnodejs\b"],
        "Express": [r"\bexpress\.?js\b", r"\bexpressjs\b"],
        "Vue": [r"\bvue\.?js\b", r"\bvuejs\b"],
        "Angular": [r"\bangular\b"],
        "Spring Boot": [r"\bspring\s+boot\b"],
        "Tailwind CSS": [r"\btailwind\b", r"\btailwindcss\b"],
        "Pandas": [r"\bpandas\b"],
        "NumPy": [r"\bnumpy\b"],
        "Scikit-learn": [r"\bscikit-?learn\b", r"\bsklearn\b"],
        "PyTorch": [r"\bpytorch\b"],
        "TensorFlow": [r"\btensorflow\b"],
        "Streamlit": [r"\bstreamlit\b"],
        "LangChain": [r"\blangchain\b"],
        "httpx": [r"\bhttpx\b"],
    },
    "Data & Storage": {
        "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b", r"\bpsql\b"],
        "MySQL": [r"\bmysql\b"],
        "SQLite": [r"\bsqlite\b", r"\bsqlite3\b"],
        "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
        "Redis": [r"\bredis\b"],
        "Elasticsearch": [r"\belasticsearch\b"],
        "Kafka": [r"\bkafka\b"],
        "Airflow": [r"\bairflow\b"],
        "Snowflake": [r"\bsnowflake\b"],
        "BigQuery": [r"\bbigquery\b"],
        "ETL": [r"\betl\b"],
        "Data Modeling": [r"\bdata\s+modeling\b"],
    },
    "Cloud & DevOps": {
        "Docker": [r"\bdocker\b", r"\bdockerfile\b", r"\bcontaineriz\w*\b"],
        "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
        "AWS": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
        "Azure": [r"\bazure\b"],
        "GCP": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
        "Terraform": [r"\bterraform\b"],
        "GitHub Actions": [r"\bgithub\s+actions\b"],
        "CI/CD": [r"\bci/?cd\b", r"\bcontinuous\s+integration\b"],
        "Linux": [r"\blinux\b", r"\bubuntu\b"],
        "Nginx": [r"\bnginx\b"],
        "Prometheus": [r"\bprometheus\b"],
        "Grafana": [r"\bgrafana\b"],
    },
    "APIs & Architecture": {
        "REST API": [r"\brest\s+apis?\b", r"\brestful\b", r"\brest\s+services?\b"],
        "GraphQL": [r"\bgraphql\b"],
        "gRPC": [r"\bgrpc\b"],
        "WebSockets": [r"\bwebsockets?\b"],
        "Microservices": [r"\bmicroservices?\b"],
        "Async/Await": [r"\basyncio\b", r"\basync/?await\b", r"\basynchronous\b"],
        "Caching": [r"\bcaching\b", r"\bcache\b"],
        "Rate Limiting": [r"\brate\s+limit\w*\b"],
        "OAuth": [r"\boauth2?\b"],
        "JWT": [r"\bjwt\b", r"\bjson\s+web\s+tokens?\b"],
        "OpenAPI": [r"\bopenapi\b", r"\bswagger\b"],
        "Webhooks": [r"\bwebhooks?\b"],
    },
    "Testing, AI & Practices": {
        "Pytest": [r"\bpytest\b"],
        "Unit Testing": [r"\bunit\s+tests?\b", r"\bunit\s+testing\b"],
        "Integration Testing": [r"\bintegration\s+tests?\b", r"\bintegration\s+testing\b"],
        "TDD": [r"\btdd\b", r"\btest-?driven\b"],
        "Playwright": [r"\bplaywright\b"],
        "Selenium": [r"\bselenium\b"],
        "Git": [r"\bgit\b(?!hub|lab)"],
        "GitHub": [r"\bgithub\b(?!\s+actions\b)"],
        "Agile": [r"\bagile\b", r"\bscrum\b"],
        "Logging": [r"\blogging\b", r"\bstructured\s+logs?\b"],
        "Monitoring": [r"\bmonitoring\b", r"\bobservability\b"],
        "System Design": [r"\bsystem\s+design\b"],
        "LLM APIs": [r"\bllm\s+apis?\b", r"\bopenai\b", r"\bgemini\b", r"\banthropic\b", r"\bclaude\b"],
        "Prompt Engineering": [r"\bprompt\s+engineering\b"],
        "RAG": [r"\brag\b", r"\bretrieval-?augmented\b"],
        "AI Coding Tools": [r"\bcopilot\b", r"\bco-?pilot\b", r"\bcodex\b", r"\bai\s+tools?\b", r"\bcursor\b"],
    },
}

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "we", "with", "you", "your", "our", "will", "using", "used", "experience",
        "years", "year", "strong", "ability", "work", "working", "team", "role",
        "looking", "build", "building", "knowledge", "good", "skills", "skill",
        "plus", "preferred", "required", "must", "nice", "etc", "into", "about",
        "their", "they", "them", "who", "what", "when", "where", "how", "can",
        "all", "any", "more", "other", "also", "such", "well", "across", "both",
    }
)

# Precompile regexes once at module import for fast repeated matching.
_COMPILED_TAXONOMY: list[tuple[str, str, list[re.Pattern[str]]]] = [
    (category, skill, [re.compile(pattern, re.IGNORECASE) for pattern in patterns])
    for category, skills in SKILL_TAXONOMY.items()
    for skill, patterns in skills.items()
]

_SKILL_TO_CATEGORY: dict[str, str] = {
    skill: category
    for category, skills in SKILL_TAXONOMY.items()
    for skill in skills
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#._-]*")


def extract_skills(text: str) -> set[str]:
    """Return canonical skill names detected in free text."""
    found: set[str] = set()
    for _, skill, patterns in _COMPILED_TAXONOMY:
        if any(pattern.search(text) for pattern in patterns):
            found.add(skill)
    return found


def map_github_terms_to_skills(terms: Iterable[str]) -> list[str]:
    """Map GitHub repository languages and topics into canonical skill names."""
    combined = " ".join(term.replace("-", " ").replace("_", " ") for term in terms if term)
    # Direct exact match for languages like "Go" or "R" that are unambiguous in repo metadata.
    exact_map = {
        "go": "Go",
        "r": "R",
        "c++": "C++",
        "c#": "C#",
        "jupyter notebook": "Python",
        "shell": "Bash",
        "dockerfile": "Docker",
    }
    found = extract_skills(combined)
    for term in terms:
        mapped = exact_map.get(term.strip().lower())
        if mapped:
            found.add(mapped)
    return sorted(found)


def _tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._-")
        if len(cleaned) >= 2 and cleaned not in STOPWORDS:
            tokens.append(cleaned)
    return tokens


def cosine_keyword_similarity(resume_text: str, jd_text: str) -> float:
    """Compute term-frequency cosine similarity between resume and JD (0–100)."""
    vec_a = Counter(_tokenize(resume_text))
    vec_b = Counter(_tokenize(jd_text))
    if not vec_a or not vec_b:
        return 0.0

    shared = set(vec_a) & set(vec_b)
    dot = sum(vec_a[token] * vec_b[token] for token in shared)
    norm_a = math.sqrt(sum(count * count for count in vec_a.values()))
    norm_b = math.sqrt(sum(count * count for count in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return round((dot / (norm_a * norm_b)) * 100, 1)


def _build_suggestions(
    matched_skills: list[str],
    missing_skills: list[str],
    github_verified_skills: list[str],
    keyword_overlap: float,
) -> list[str]:
    suggestions: list[str] = []

    if missing_skills:
        top_missing = ", ".join(missing_skills[:5])
        suggestions.append(
            f"Address top JD gaps explicitly (only if you have genuine hands-on work): {top_missing}."
        )
        first_gap = missing_skills[0]
        suggestions.append(
            f"If you know {first_gap}, add one concrete bullet: "
            f"\"Built [feature] using {first_gap}, improving [metric] by [X%].\""
        )

    if github_verified_skills:
        gh_list = ", ".join(github_verified_skills[:5])
        suggestions.append(
            f"Your public GitHub repos show evidence of {gh_list} — consider highlighting them directly on your resume."
        )

    if keyword_overlap < 35:
        suggestions.append(
            "Overall wording overlap is low; mirror the job description's exact phrasing for tools and responsibilities you already did."
        )

    if not matched_skills and not missing_skills:
        suggestions.append(
            "Few standard technical keywords were detected in the JD — paste the full requirements section for a sharper breakdown."
        )

    if not suggestions:
        suggestions.append(
            "Strong alignment! Lead your resume bullets with quantified outcomes and link the most relevant GitHub repo at the top."
        )

    return suggestions


def analyze_resume_vs_jd(
    resume_text: str,
    jd_text: str,
    github_inferred_skills: Iterable[str] | None = None,
) -> dict:
    """Compare resume text (plus optional GitHub repo skills) against a JD."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    github_skills = set(github_inferred_skills or [])

    combined_candidate_skills = resume_skills | github_skills
    matched_skills = sorted(jd_skills & combined_candidate_skills)
    missing_skills = sorted(jd_skills - combined_candidate_skills)
    github_verified_skills = sorted((jd_skills & github_skills) - resume_skills)
    bonus_skills = sorted(resume_skills - jd_skills)[:12]

    keyword_overlap = cosine_keyword_similarity(resume_text, jd_text)
    if jd_skills:
        skill_coverage = round((len(matched_skills) / len(jd_skills)) * 100, 1)
        match_score = round((0.75 * skill_coverage) + (0.25 * keyword_overlap), 1)
    else:
        skill_coverage = keyword_overlap
        match_score = keyword_overlap

    category_scores = []
    for category in SKILL_TAXONOMY:
        cat_jd = sorted(s for s in jd_skills if _SKILL_TO_CATEGORY[s] == category)
        if not cat_jd:
            continue
        cat_matched = [s for s in cat_jd if s in combined_candidate_skills]
        cat_missing = [s for s in cat_jd if s not in combined_candidate_skills]
        cat_score = round((len(cat_matched) / len(cat_jd)) * 100, 1)
        category_scores.append(
            {
                "category": category,
                "matched": cat_matched,
                "missing": cat_missing,
                "score": cat_score,
            }
        )

    suggestions = _build_suggestions(
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        github_verified_skills=github_verified_skills,
        keyword_overlap=keyword_overlap,
    )

    return {
        "match_score": match_score,
        "keyword_overlap_score": keyword_overlap,
        "skill_coverage_score": skill_coverage,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "github_verified_skills": github_verified_skills,
        "bonus_skills": bonus_skills,
        "category_scores": category_scores,
        "suggestions": suggestions,
    }
