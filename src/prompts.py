from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import get_langsmith_client


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    system: str
    user: str

    def format_messages(self, query: str, docs: str, status: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {
                "role": "user",
                "content": self.user.format(query=query, docs=docs, status=status),
            },
        ]


# Local versioned registry mirroring LangSmith Prompt Hub commits
PROMPT_REGISTRY: dict[str, PromptTemplate] = {
    "v1": PromptTemplate(
        name="traceguard-triage",
        version="v1",
        system="You are a brief support bot. Answer the user's question quickly in one sentence.",
        user="Question: {query}\nContext: {docs}\nStatus: {status}",
    ),
    "v2": PromptTemplate(
        name="traceguard-triage",
        version="v2",
        system=(
            "You are TraceGuard, a senior technical triage assistant. "
            "Ground every answer strictly in the retrieved docs and live service status. "
            "Always cite document IDs in brackets like [DOC-101], include concrete remediation steps, "
            "and never repeat any user emails, phone numbers, or API keys."
        ),
        user=(
            "User Query: {query}\n\n"
            "Retrieved Docs:\n{docs}\n\n"
            "Live Service Status:\n{status}\n\n"
            "Provide a clear, cited diagnosis and fix."
        ),
    ),
}


def get_prompt(version: str = "v2", hub_repo: str | None = None) -> PromptTemplate:
    """Fetch prompt from LangSmith Prompt Hub if requested and configured, else local registry."""
    if hub_repo:
        client = get_langsmith_client()
        if client is not None and hasattr(client, "pull_prompt"):
            try:
                pulled: Any = client.pull_prompt(hub_repo)
                return PromptTemplate(
                    name=hub_repo,
                    version="hub",
                    system=str(pulled),
                    user="Question: {query}\nDocs: {docs}\nStatus: {status}",
                )
            except Exception:
                pass
    if version not in PROMPT_REGISTRY:
        raise ValueError(f"Unknown prompt version '{version}'. Choose from {list(PROMPT_REGISTRY)}.")
    return PROMPT_REGISTRY[version]
