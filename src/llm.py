"""Client unico per i provider LLM supportati."""

from __future__ import annotations

import os
from dataclasses import dataclass

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 120
MAX_RESPONSE_TOKENS = 1024


@dataclass(frozen=True)
class LLMConfig:
    """Configurazione caricata dall'ambiente per un provider LLM."""

    provider: str
    model: str
    api_key: str | None = None
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL


def load_config() -> LLMConfig:
    """Carica e valida provider e parametri dal file .env o dall'ambiente."""
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider not in {"anthropic", "openai", "ollama"}:
        raise ValueError("LLM_PROVIDER deve essere anthropic, openai oppure ollama.")

    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("Imposta LLM_MODEL nel file .env.")

    api_key = None
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY è obbligatoria per il provider Anthropic.")
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY è obbligatoria per il provider OpenAI.")

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/"),
    )


def generate_response(
    system_prompt: str,
    user_prompt: str,
    config: LLMConfig | None = None,
) -> str:
    """Invia i prompt al provider configurato e restituisce il testo generato."""
    settings = config or load_config()
    if settings.provider == "anthropic":
        from anthropic import Anthropic

        client = Anthropic(api_key=settings.api_key)
        response = client.messages.create(
            model=settings.model,
            max_tokens=MAX_RESPONSE_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        if not text:
            raise RuntimeError("Il provider Anthropic ha restituito una risposta vuota.")
        return text

    if settings.provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=settings.api_key)
        response = client.chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError("Il provider OpenAI ha restituito una risposta vuota.")
        return text

    try:
        response = requests.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Errore nella comunicazione con Ollama: {error}"
        ) from error

    try:
        text = response.json()["message"]["content"]
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Ollama ha restituito una risposta in formato non valido.") from error
    if not text:
        raise RuntimeError("Ollama ha restituito una risposta vuota.")
    return text
