from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.evaluators import ALL_EVALUATORS
from src.agent import run_triage_agent
from src.config import get_langsmith_client

DATASET_PATH = Path("data/eval_dataset.jsonl")
DATASET_NAME = "traceguard-regression-v1"


def load_local_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sync_dataset_to_langsmith(examples: list[dict[str, Any]]) -> None:
    """Upload golden examples to LangSmith Dataset when LANGSMITH_API_KEY is configured."""
    client = get_langsmith_client()
    if client is None:
        return
    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Golden regression set for TraceGuard triage agent.",
        )
        client.create_examples(
            inputs=[ex["inputs"] for ex in examples],
            outputs=[ex["outputs"] for ex in examples],
            dataset_id=dataset.id,
        )


def evaluate_version(prompt_version: str, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(examples, start=1):
        res = run_triage_agent(
            query=ex["inputs"]["query"],
            service=ex["inputs"].get("service"),
            thread_id=f"eval-{prompt_version}-{idx}",
            prompt_version=prompt_version,
        )
        outputs = {"answer": res.answer, "citations": res.citations, "tool_used": res.tool_used}
        scores = {ev(outputs, ex["outputs"])["key"]: ev(outputs, ex["outputs"])["score"] for ev in ALL_EVALUATORS}
        rows.append({"case": idx, "query": ex["inputs"]["query"][:42], **scores})
    return rows


def main() -> None:
    examples = load_local_dataset()
    sync_dataset_to_langsmith(examples)

    v1_rows = evaluate_version("v1", examples)
    v2_rows = evaluate_version("v2", examples)

    print("\n=== TraceGuard Experiment Comparison (v1 vs v2) ===")
    print(f"{'Case':<5} {'Query':<44} {'v1 Rubric':>10} {'v2 Rubric':>10} {'Delta':>8}")
    print("-" * 82)
    for r1, r2 in zip(v1_rows, v2_rows):
        delta = round(r2["rubric_overall"] - r1["rubric_overall"], 3)
        sign = "+" if delta >= 0 else ""
        print(
            f"{r1['case']:<5} {r1['query']:<44} "
            f"{r1['rubric_overall']:>10.3f} {r2['rubric_overall']:>10.3f} {sign}{delta:>7.3f}"
        )

    avg_v1 = sum(r["rubric_overall"] for r in v1_rows) / len(v1_rows)
    avg_v2 = sum(r["rubric_overall"] for r in v2_rows) / len(v2_rows)
    print("-" * 82)
    print(f"AVERAGE RUBRIC SCORE -> v1: {avg_v1:.3f} | v2: {avg_v2:.3f} | lift: {avg_v2 - avg_v1:+.3f}\n")


if __name__ == "__main__":
    main()
