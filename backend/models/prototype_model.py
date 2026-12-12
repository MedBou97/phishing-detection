"""Provider configuration and local audit logging for the prototype."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from smolagents import Model, OpenAIModel
from smolagents.models import REMOVE_PARAMETER, get_tool_json_schema


def load_provider(*, requests_per_minute: float | None = None) -> OpenAIModel:
    backend = Path(__file__).resolve().parents[1]
    load_dotenv(backend / ".env")
    load_dotenv(backend.parent / ".env")
    provider = os.getenv("LLM_PROVIDER", "gemini")
    if provider == "gemini":
        model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in backend/.env or the environment.")
    elif provider == "openai_compatible":
        model = os.getenv("LLM_MODEL")
        base_url = os.getenv("LLM_BASE_URL")
        key = os.getenv("LLM_API_KEY")
        if not all((model, base_url, key)):
            raise ValueError("Set LLM_MODEL, LLM_BASE_URL, and LLM_API_KEY.")
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    configured_rate = os.getenv("LLM_REQUESTS_PER_MINUTE")
    if configured_rate:
        requests_per_minute = float(configured_rate)
        if not 0 < requests_per_minute <= 600:
            raise ValueError(
                "LLM_REQUESTS_PER_MINUTE must be greater than 0 and at most 600."
            )

    # Disable library retries so each generation corresponds to one API attempt.
    return OpenAIModel(
        model_id=model,
        api_base=base_url,
        api_key=key,
        client_kwargs={"max_retries": 0, "timeout": 45.0},
        retry=False,
        requests_per_minute=requests_per_minute,
        stop=REMOVE_PARAMETER,
    )


class AuditedModel(Model):
    """Log each agent's model interaction and allow one tool call per turn."""

    def __init__(self, provider: Model, agent: str, log_path: Path):
        super().__init__(model_id=provider.model_id)
        self.provider = provider
        self.agent = agent
        self.log_path = log_path

    def generate(self, messages, **kwargs):
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "agent": self.agent,
            "model": self.model_id,
            "request": {
                "messages": [
                    message if isinstance(message, dict) else message.dict()
                    for message in messages
                ],
                "tools": [
                    get_tool_json_schema(tool)
                    for tool in kwargs.get("tools_to_call_from") or []
                ],
            },
        }
        start = perf_counter()
        try:
            response = self.provider.generate(messages, **kwargs)
        except Exception as error:
            entry["error"] = {
                "type": type(error).__name__,
                "status": getattr(error, "status_code", None),
            }
            raise RuntimeError(
                f"{self.agent} model call failed: {entry['error']}"
            ) from None
        else:
            entry["response"] = response.dict()
        finally:
            entry["duration_seconds"] = perf_counter() - start
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, default=str) + "\n")

        if len(response.tool_calls or []) > 1:
            raise ValueError("Only one tool call per model response is allowed.")
        return response
