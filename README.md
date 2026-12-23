# TraceGuard — End-to-End LangSmith Observability & Evals Project

A 15-file, runnable Python project demonstrating every core LangSmith concept on a realistic **RAG + Tool-Calling Support Triage Agent**.

It runs **offline out of the box** (with a deterministic local LLM fallback so you can test traces, privacy redaction, evals, and monitoring immediately) and switches automatically to **live LangSmith + OpenAI** when API keys are set in `.env`.

## Concept-to-File Map

| LangSmith Concept | Project File(s) | What It Demonstrates |
| :--- | :--- | :--- |
| Tracing, Runs & Span Trees | `src/agent.py`, `src/tools.py` | Nested `@traceable` parent/child runs (`chain`, `retriever`, `tool`, `llm`) |
| Tags, Metadata & Threads | `src/agent.py`, `src/api.py` | Grouping multi-turn chats by `thread_id`, slicing by `prompt_version`, `env`, `user_tier` |
| Datasets & Regression Sets | `data/eval_dataset.jsonl`, `evals/run_experiment.py` | Golden `(input, expected)` test cases synced to LangSmith Datasets |
| Evaluators & Experiments | `evals/evaluators.py`, `evals/run_experiment.py` | Deterministic + LLM-as-a-judge scoring and `v1` vs `v2` side-by-side comparison |
| Prompt Hub & Versioning | `src/prompts.py` | Versioned prompt registry (`v1` vs `v2`) with LangSmith Prompt Hub push/pull |
| Human Feedback & Queues | `src/feedback.py`, `src/api.py` | Logging thumbs-up/down to `run_id` and routing low-confidence runs to an annotation queue |
| Monitoring & Privacy | `src/privacy.py`, `src/monitor.py` | PII/secret redaction before tracing + latency, error-rate, and token-cost alerts |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 1. Run automated tests (no API keys required)
```bash
PYTHONPATH=. pytest -v
```

### 2. Run the `v1` vs `v2` evaluation experiment
```bash
PYTHONPATH=. python evals/run_experiment.py
```

### 3. Start the FastAPI server
```bash
PYTHONPATH=. uvicorn src.api:app --reload
```

Send a chat request and then submit human feedback using the returned `run_id`:
```bash
curl -X POST [http://127.0.0.1:8000/chat](http://127.0.0.1:8000/chat) \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I fix a 429 rate limit on the payments API? Contact me at dev@example.com", "thread_id": "sess-01", "prompt_version": "v2"}'

curl -X POST [http://127.0.0.1:8000/feedback](http://127.0.0.1:8000/feedback) \
  -H "Content-Type: application/json" \
  -d '{"run_id": "<PASTE_RUN_ID>", "score": 1.0, "comment": "Accurate fix and cited docs"}'
```
