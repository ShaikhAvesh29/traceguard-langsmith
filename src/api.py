from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent import run_triage_agent
from src.feedback import feedback_manager
from src.monitor import monitor

app = FastAPI(title="TraceGuard LangSmith Triage API", version="1.0.0")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=3)
    service: str | None = None
    thread_id: str | None = None
    user_tier: str = "standard"
    prompt_version: str = "v2"


class FeedbackRequest(BaseModel):
    run_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    comment: str = ""


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, object]:
    result = run_triage_agent(
        query=req.query,
        service=req.service,
        thread_id=req.thread_id,
        user_tier=req.user_tier,
        prompt_version=req.prompt_version,
    )
    queued = feedback_manager.maybe_enqueue_for_review(
        run_id=result.run_id,
        query=req.query,
        answer=result.answer,
        confidence=result.confidence,
    )
    return {
        "run_id": result.run_id,
        "thread_id": result.thread_id,
        "prompt_version": result.prompt_version,
        "answer": result.answer,
        "citations": result.citations,
        "confidence": result.confidence,
        "queued_for_review": queued,
        "latency_ms": result.latency_ms,
    }


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, object]:
    record = feedback_manager.log_human_feedback(
        run_id=req.run_id,
        score=req.score,
        comment=req.comment,
    )
    return {"status": "recorded", "run_id": record.run_id, "score": record.score}


@app.get("/metrics")
def get_metrics() -> dict[str, object]:
    return {
        "monitor": monitor.summary(),
        "annotation_queue_size": len(feedback_manager.annotation_queue),
        "feedback_count": len(feedback_manager.local_feedback),
    }
