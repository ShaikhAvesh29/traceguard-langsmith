from __future__ import annotations

from evals.run_experiment import evaluate_version, load_local_dataset
from src.agent import run_triage_agent
from src.feedback import FeedbackManager
from src.monitor import AlertThresholds, ProductionMonitor
from src.privacy import contains_pii, redact_text


def test_pii_redaction_scrubs_email_and_keys() -> None:
    raw = "Reach me at dev@company.org with key sk-abcdef1234567890 or 9876543210"
    cleaned = redact_text(raw)
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_API_KEY]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert not contains_pii(cleaned)


def test_v2_outperforms_v1_on_regression_dataset() -> None:
    examples = load_local_dataset()
    v1_rows = evaluate_version("v1", examples)
    v2_rows = evaluate_version("v2", examples)
    avg_v1 = sum(r["rubric_overall"] for r in v1_rows) / len(v1_rows)
    avg_v2 = sum(r["rubric_overall"] for r in v2_rows) / len(v2_rows)
    assert avg_v2 > avg_v1
    assert all(r["privacy_safe"] == 1.0 for r in v2_rows)


def test_low_confidence_routes_to_annotation_queue() -> None:
    fm = FeedbackManager(low_confidence_threshold=0.70)
    res = run_triage_agent("How do I bake sourdough bread?", service="unknown", prompt_version="v2")
    queued = fm.maybe_enqueue_for_review(res.run_id, "sourdough", res.answer, res.confidence)
    assert queued is True
    assert len(fm.annotation_queue) == 1


def test_monitor_flags_threshold_breaches() -> None:
    m = ProductionMonitor(thresholds=AlertThresholds(max_p95_latency_ms=100.0, max_error_rate=0.10))
    m.record(latency_ms=250.0, tokens=500, error=True)
    alerts = m.check_alerts()
    assert any("HIGH_LATENCY" in a for a in alerts)
    assert any("HIGH_ERROR_RATE" in a for a in alerts)
