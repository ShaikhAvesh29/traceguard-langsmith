from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.config import get_langsmith_client


@dataclass
class FeedbackRecord:
    run_id: str
    key: str
    score: float
    comment: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FeedbackManager:
    """Logs explicit human feedback and routes low-confidence runs to an annotation queue."""

    def __init__(self, low_confidence_threshold: float = 0.70) -> None:
        self.low_confidence_threshold = low_confidence_threshold
        self.local_feedback: list[FeedbackRecord] = []
        self.annotation_queue: list[dict[str, Any]] = []

    def log_human_feedback(
        self,
        run_id: str,
        score: float,
        comment: str = "",
        key: str = "user_thumb",
    ) -> FeedbackRecord:
        record = FeedbackRecord(run_id=run_id, key=key, score=score, comment=comment)
        self.local_feedback.append(record)

        client = get_langsmith_client()
        if client is not None:
            client.create_feedback(
                run_id=run_id,
                key=key,
                score=score,
                comment=comment,
            )
        return record

    def maybe_enqueue_for_review(
        self,
        run_id: str,
        query: str,
        answer: str,
        confidence: float,
        queue_name: str = "traceguard-low-confidence",
    ) -> bool:
        """Route uncertain traces to reviewers so they can label and promote to datasets."""
        if confidence >= self.low_confidence_threshold:
            return False

        item = {
            "run_id": run_id,
            "queue_name": queue_name,
            "confidence": confidence,
            "query": query,
            "answer": answer,
        }
        self.annotation_queue.append(item)

        client = get_langsmith_client()
        if client is not None and hasattr(client, "add_runs_to_annotation_queue"):
            try:
                queues = list(client.list_annotation_queues(name=queue_name))
                queue_id = queues[0].id if queues else client.create_annotation_queue(name=queue_name).id
                client.add_runs_to_annotation_queue(queue_id=queue_id, run_ids=[run_id])
            except Exception:
                pass
        return True


feedback_manager = FeedbackManager()
