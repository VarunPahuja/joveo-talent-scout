"""Runtime configuration.

Everything sensitive comes from the environment (see .env.example).
The app refuses to start without the keys it needs, with a message that says
which key is missing, so a reviewer never has to guess.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class MissingKey(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str
    adzuna_app_key: str
    llm_provider: str
    google_api_key: str | None
    openai_api_key: str | None
    llm_model: str

    @classmethod
    def load(cls) -> "Settings":
        app_id = os.getenv("ADZUNA_APP_ID", "").strip()
        app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        google_key = os.getenv("GOOGLE_API_KEY", "").strip() or None
        openai_key = os.getenv("OPENAI_API_KEY", "").strip() or None

        missing = []
        if not app_id:
            missing.append("ADZUNA_APP_ID")
        if not app_key:
            missing.append("ADZUNA_APP_KEY")
        if provider == "gemini" and not google_key:
            missing.append("GOOGLE_API_KEY")
        if provider == "openai" and not openai_key:
            missing.append("OPENAI_API_KEY")
        if missing:
            raise MissingKey(
                "Missing environment variables: " + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in."
            )

        default_model = "gemini-2.0-flash" if provider == "gemini" else "gpt-4o-mini"
        return cls(
            adzuna_app_id=app_id,
            adzuna_app_key=app_key,
            llm_provider=provider,
            google_api_key=google_key,
            openai_api_key=openai_key,
            llm_model=os.getenv("LLM_MODEL", default_model).strip(),
        )


def get_llm(temperature: float = 0.0):
    """Return a chat model for the configured provider.

    Both providers are wired the same way so the graph does not care which one
    is in use.
    """
    settings = Settings.load()
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
