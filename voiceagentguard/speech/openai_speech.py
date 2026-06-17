"""OpenAI speech adapters: transcription and TTS.

    from openai import OpenAI
    client = OpenAI()
    client.audio.transcriptions.create(model=..., file=...)
    client.audio.speech.create(model=..., voice=..., input=...)
"""
from __future__ import annotations

import os
from typing import Any

from .base import STT, TTS, ASRResult


def _client(api_key: str | None):
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install openai") from e
    return OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))


class OpenAISTT(STT):
    name = "openai"

    def __init__(self, api_key: str | None = None,
                 model: str = "gpt-4o-transcribe") -> None:
        self._client = _client(api_key)
        self.model = model

    def transcribe_file(self, path: str, **kwargs: Any) -> ASRResult:
        with open(path, "rb") as fh:
            resp = self._client.audio.transcriptions.create(
                model=self.model, file=fh,
            )
        text = getattr(resp, "text", "") or ""
        # OpenAI transcription does not expose token confidence by default;
        # treat as high-confidence and let downstream stability rules apply.
        return ASRResult(text=text, confidence=0.95, provider=self.name, raw=resp)


class OpenAITTS(TTS):
    name = "openai"

    def __init__(self, api_key: str | None = None,
                 model: str = "gpt-4o-mini-tts", voice: str = "alloy") -> None:
        self._client = _client(api_key)
        self.model = model
        self.voice = voice

    def synthesize(self, text: str, out_path: str, **kwargs: Any) -> str:
        resp = self._client.audio.speech.create(
            model=kwargs.get("model", self.model),
            voice=kwargs.get("voice", self.voice),
            input=text,
        )
        resp.stream_to_file(out_path)
        return out_path
