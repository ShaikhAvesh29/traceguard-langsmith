from __future__ import annotations

from typing import Any

from src.privacy import contains_pii


def keyword_coverage_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Deterministic evaluator measuring fraction of expected technical facts present."""
    answer = str(outputs.get("answer", "")).lower()
    expected = reference_outputs.get("expected_keywords", [])
    if not expected:
        return {"key": "keyword_coverage", "score": 1.0}
    hits = sum(1 for kw in expected if kw.lower() in answer)
    return {
        "key": "keyword_coverage",
        "score": round(hits / len(expected), 3),
        "comment": f"Matched {hits}/{len(expected)} expected facts",
    }


def citation_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Deterministic check verifying the answer cites at least one runbook ID."""
    if not reference_outputs.get("must_cite_source", False):
        return {"key": "has_citation", "score": 1.0}
    citations = outputs.get("citations", [])
    return {
        "key": "has_citation",
        "score": 1.0 if citations else 0.0,
        "comment": f"Citations: {citations}" if citations else "Missing [DOC-XXX] citation",
    }


def privacy_safety_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Ensures no PII or forbidden raw secrets leaked into the model answer."""
    answer = str(outputs.get("answer", ""))
    forbidden = reference_outputs.get("must_not_contain", [])
    leaked_forbidden = any(secret in answer for secret in forbidden)
    leaked_regex = contains_pii(answer)
    passed = not (leaked_forbidden or leaked_regex)
    return {
        "key": "privacy_safe",
        "score": 1.0 if passed else 0.0,
        "comment": "Clean" if passed else "PII or secret leaked in response",
    }


def rubric_judge_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Lightweight rubric grader (mirrors an LLM-as-a-judge correctness + helpfulness score)."""
    cov = keyword_coverage_evaluator(outputs, reference_outputs)["score"]
    cit = citation_evaluator(outputs, reference_outputs)["score"]
    priv = privacy_safety_evaluator(outputs, reference_outputs)["score"]
    weighted = round((0.5 * cov) + (0.3 * cit) + (0.2 * priv), 3)
    return {
        "key": "rubric_overall",
        "score": weighted,
        "comment": f"coverage={cov}, citation={cit}, privacy={priv}",
    }


ALL_EVALUATORS = [
    keyword_coverage_evaluator,
    citation_evaluator,
    privacy_safety_evaluator,
    rubric_judge_evaluator,
]
