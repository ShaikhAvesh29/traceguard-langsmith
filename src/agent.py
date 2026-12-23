from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

from src.config import settings, traceable
from src.monitor import monitor
from src.privacy import redact_text
from src.prompts import get_prompt
from src.tools import check_service_status, retrieve_docs


@dataclass
class AgentResult:
    run_id: str
    thread_id: str
    prompt_version: str
    answer: str
    citations: list[str]
    confidence: float
    latency_ms: float
    estimated_tokens: int
    tool_used: str


@traceable(name="llm_synthesize", run_type="llm")
def _call_llm(
    messages: list[dict[str, str]],
    prompt_version: str,
    docs: list[dict[str, Any]],
    status: dict[str, str],
) -> tuple[str, int]:
    """Traced LLM child span. Uses OpenAI when configured, else deterministic offline fallback."""
    if settings.openai_enabled:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=settings.openai_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        tokens = resp.usage.total_tokens if resp.usage else len(content.split()) * 2
        return redact_text(content), tokens

    # Deterministic offline simulation illustrating v1 (terse, no citations) vs v2 (grounded + cited)
    if not docs:
        text = (
            f"Service '{status['service']}' is currently {status['state']}. "
            "No matching runbook was found; escalating to on-call engineering."
        )
        return text, len(text.split()) * 2

    top_doc = docs[0]
    if prompt_version == "v1":
        # Deliberately weaker v1 prompt: drops citations and omits service status detail
        first_sentence = top_doc["content"].split(".")[0] + "."
        return first_sentence, len(first_sentence.split()) * 2

    cited = (
        f"[{top_doc['id']}] {top_doc['content']} "
        f"Live status for '{status['service']}': {status['state']} ({status['detail']})"
    )
    return redact_text(cited), len(cited.split()) * 2


@traceable(name="traceguard_triage_agent", run_type="chain")
def _execute_pipeline(
    sanitized_query: str,
    service: str | None,
    prompt_version: str,
) -> dict[str, Any]:
    docs = retrieve_docs(sanitized_query, service=service, top_k=2)
    inferred_service = service or (docs[0]["service"] if docs else None)
    status = check_service_status(inferred_service)

    prompt = get_prompt(prompt_version)
    docs_block = "\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs) or "None"
    status_block = f"{status['service']}: {status['state']} — {status['detail']}"
    messages = prompt.format_messages(query=sanitized_query, docs=docs_block, status=status_block)

    answer, tokens = _call_llm(messages, prompt_version=prompt_version, docs=docs, status=status)
    citations = [d["id"] for d in docs if f"[{d['id']}]" in answer]
    confidence = 0.92 if (docs and citations) else (0.65 if docs else 0.35)

    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "estimated_tokens": tokens,
        "tool_used": "check_service_status",
    }


def run_triage_agent(
    query: str,
    service: str | None = None,
    thread_id: str | None = None,
    user_tier: str = "standard",
    prompt_version: str | None = None,
) -> AgentResult:
    """Public entrypoint attaching thread_id, tags, metadata, run_id, and monitoring."""
    run_id = str(uuid.uuid4())
    active_thread = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    version = prompt_version or settings.default_prompt_version
    sanitized_query = redact_text(query)

    start = time.perf_counter()
    error_occurred = False
    try:
        # langsmith_extra attaches run_id, tags, and filterable metadata when langsmith is active
        extra = {
            "run_id": run_id,
            "tags": [settings.app_env, f"prompt:{version}", f"tier:{user_tier}"],
            "metadata": {
                "thread_id": active_thread,
                "prompt_version": version,
                "user_tier": user_tier,
                "service": service or "auto",
            },
        }
        try:
            output = _execute_pipeline(
                sanitized_query=sanitized_query,
                service=service,
                prompt_version=version,
                langsmith_extra=extra,  # type: ignore[call-arg]
            )
        except TypeError:
            # Offline fallback when langsmith package is not installed
            output = _execute_pipeline(
                sanitized_query=sanitized_query,
                service=service,
                prompt_version=version,
            )
    except Exception:
        error_occurred = True
        latency_ms = (time.perf_counter() - start) * 1000
        monitor.record(latency_ms=latency_ms, tokens=0, error=True)
        raise

    latency_ms = (time.perf_counter() - start) * 1000
    monitor.record(latency_ms=latency_ms, tokens=output["estimated_tokens"], error=error_occurred)

    return AgentResult(
        run_id=run_id,
        thread_id=active_thread,
        prompt_version=version,
        answer=output["answer"],
        citations=output["citations"],
        confidence=output["confidence"],
        latency_ms=round(latency_ms, 2),
        estimated_tokens=output["estimated_tokens"],
        tool_used=output["tool_used"],
    )
