from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langsmith import Client, traceable
    from langsmith.anonymizer import create_anonymizer
    LANGSMITH_AVAILABLE = True
except ImportError:
    Client = None  # type: ignore
    LANGSMITH_AVAILABLE = False

    def traceable(*args: Any, **kwargs: Any) -> Callable:
        """Graceful no-op decorator when langsmith is not installed."""
        if args and callable(args[0]):
            return args[0]

        def decorator(fn: Callable) -> Callable:
            return fn

        return decorator

from src.privacy import scrub_payload


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "dev")
    langsmith_tracing: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "traceguard-dev")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    default_prompt_version: str = os.getenv("DEFAULT_PROMPT_VERSION", "v2")

    @property
    def langsmith_enabled(self) -> bool:
        return LANGSMITH_AVAILABLE and self.langsmith_tracing and bool(self.langsmith_api_key)

    @property
    def openai_enabled(self) -> bool:
        return bool(self.openai_api_key)


settings = Settings()


def get_langsmith_client() -> Any:
    """Return a privacy-hardened LangSmith Client if configured, else None."""
    if not settings.langsmith_enabled:
        return None
    return Client(
        api_key=settings.langsmith_api_key,
        anonymizer=scrub_payload,
    )
