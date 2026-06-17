"""Thin OpenAI chat wrapper used by the planner and user simulator.

Centralizes the chat.completions call and a JSON-object helper so the rest of
the codebase stays provider-agnostic.

Temperature handling: older chat models accept an explicit temperature (we use
0.0 for reproducibility), but newer reasoning-class models (e.g. GPT-5.x) only
support the default temperature and reject any explicit value. We therefore send
temperature when allowed and transparently retry without it if the API reports
that the model does not support the value.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional


class OpenAIChat:
    def __init__(self, api_key: str | None = None,
                 model: str = "gpt-4o-mini") -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install openai") from e
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        # Some models reject an explicit temperature; once we learn that for a
        # model we stop sending it. Seeded with a name heuristic so the very
        # first call usually gets it right without a wasted round-trip.
        self._omit_temperature = self._defaults_temperature_only(model)

    @staticmethod
    def _defaults_temperature_only(model: str) -> bool:
        """Heuristic: reasoning-class models (gpt-5.x, o1/o3/o4) fix temperature."""
        m = (model or "").lower()
        return (m.startswith("gpt-5") or m.startswith("o1")
                or m.startswith("o3") or m.startswith("o4")
                or m == "chat-latest")

    def _create(self, *, model: str, messages, temperature: float,
                response_format: Optional[dict] = None):
        """Call the API, omitting temperature when the model only allows default.

        Retries once without temperature if the API rejects the value, so the
        wrapper works across model families without per-model configuration.
        """
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if response_format is not None:
            kwargs["response_format"] = response_format
        if not self._omit_temperature:
            kwargs["temperature"] = temperature
        try:
            return self._client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - inspect message, retry once
            msg = str(e).lower()
            if "temperature" in msg and "temperature" in kwargs:
                # model doesn't support an explicit temperature; remember + retry
                self._omit_temperature = True
                kwargs.pop("temperature", None)
                return self._client.chat.completions.create(**kwargs)
            raise

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        model: Optional[str] = None,
    ) -> str:
        resp = self._create(model=model or self.model, messages=messages,
                            temperature=temperature)
        return resp.choices[0].message.content or ""

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        model: Optional[str] = None,
    ) -> dict[str, Any]:
        resp = self._create(model=model or self.model, messages=messages,
                            temperature=temperature,
                            response_format={"type": "json_object"})
        content = resp.choices[0].message.content or "{}"
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            cleaned = content.strip().removeprefix("```json").removeprefix("```")
            cleaned = cleaned.removesuffix("```").strip()
            return json.loads(cleaned)
