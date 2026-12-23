from __future__ import annotations

from typing import Any

from src.config import traceable

KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "id": "DOC-101",
        "service": "payments",
        "title": "Handling Payments API HTTP 429 Rate Limits",
        "content": (
            "The payments API enforces a rate limit of 100 requests per minute per key. "
            "On HTTP 429 responses, read the Retry-After header and retry using exponential backoff with jitter."
        ),
    },
    {
        "id": "DOC-102",
        "service": "webhooks",
        "title": "Zero-Downtime Webhook Secret Rotation",
        "content": (
            "Enable dual-secret verification during rotation so both old and new HMAC-SHA256 signatures validate. "
            "Keep the previous secret active for 24 hours before revoking it."
        ),
    },
    {
        "id": "DOC-103",
        "service": "auth",
        "title": "JWT Expiry and Clock Skew Troubleshooting",
        "content": (
            "Access tokens expire after 15 minutes by design. Exchange your refresh token proactively "
            "at minute 13 and allow up to 30 seconds of clock skew across distributed nodes."
        ),
    },
    {
        "id": "DOC-104",
        "service": "search",
        "title": "Mitigating Search Query Timeout Spikes",
        "content": (
            "Timeout spikes usually occur during background index compaction. "
            "Lower page_size below 50, enable query caching, and check if the search cluster is degraded."
        ),
    },
]

SERVICE_STATUS: dict[str, dict[str, str]] = {
    "payments": {"state": "operational", "detail": "All regions nominal (p95=142ms)."},
    "webhooks": {"state": "operational", "detail": "Delivery queue healthy."},
    "auth": {"state": "operational", "detail": "Token issuer healthy across 3 AZs."},
    "search": {"state": "degraded", "detail": "Elevated latency during shard index re-balancing."},
}


@traceable(name="kb_retriever", run_type="retriever")
def retrieve_docs(query: str, service: str | None = None, top_k: int = 2) -> list[dict[str, Any]]:
    """Traced retriever span returning top-k relevant technical documents."""
    tokens = {tok.strip("?.,!").lower() for tok in query.split() if len(tok) > 2}
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in KNOWLEDGE_BASE:
        haystack = f"{doc['title']} {doc['content']} {doc['service']}".lower()
        overlap = sum(1 for tok in tokens if tok in haystack)
        if service and doc["service"] == service.lower():
            overlap += 4
        if overlap > 0:
            scored.append((overlap, doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


@traceable(name="check_service_status", run_type="tool")
def check_service_status(service: str | None) -> dict[str, str]:
    """Traced tool span checking live service health."""
    key = (service or "").lower().strip()
    if key in SERVICE_STATUS:
        return {"service": key, **SERVICE_STATUS[key]}
    return {"service": key or "unknown", "state": "unknown", "detail": "No service specified."}
