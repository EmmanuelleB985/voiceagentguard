"""ElevenLabs Scribe speech-to-text adapter.

    from elevenlabs.client import ElevenLabs
    client = ElevenLabs(api_key=...)
    client.speech_to_text.convert(model_id="scribe_v1", file=<bytes/handle>)

The response carries `.text`, `.words` (each with a per-word `logprob`) and an
optional `.entities` list. The SDK is an optional dependency; the import error is
raised only when the adapter is instantiated.
"""
from __future__ import annotations

import math
import os
from typing import Any

from .base import STT, ASRResult, ASRWord


class ElevenLabsSTT(STT):
    name = "elevenlabs"

    def __init__(self, api_key: str | None = None, model_id: str | None = None,
                 entity_detection=False,
                 keyterms: list[str] | None = None) -> None:
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise RuntimeError("set ELEVENLABS_API_KEY or pass api_key=")
        # keyterms is only supported on scribe_v2; auto-select it when keyterms
        # are supplied and no explicit model was requested.
        if model_id is None:
            model_id = "scribe_v2" if keyterms else "scribe_v1"
        self.model_id = model_id
        # entity_detection takes a LIST of entity types/categories (not a bool).
        # True maps to the identifiers that matter for tool-using agents; a list
        # is passed through as-is. See the API for the full vocabulary.
        if entity_detection is True:
            entity_detection = ["account_number", "generic_id", "vehicle_id",
                                "money", "name", "numerical_pii"]
        self.entity_detection = entity_detection or None
        self.keyterms = keyterms
        try:
            from elevenlabs.client import ElevenLabs  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install elevenlabs") from e
        self._client = ElevenLabs(api_key=self.api_key)

    def _extra(self) -> dict:
        extra = {}
        if self.entity_detection:
            extra["entity_detection"] = list(self.entity_detection)
        if self.keyterms:
            extra["keyterms"] = list(self.keyterms)
        return extra

    def _parse(self, resp: Any) -> ASRResult:
        words = []
        for w in (getattr(resp, "words", None) or []):
            if getattr(w, "type", "word") not in (None, "word"):
                continue  # skip spacing / audio-event tokens
            lp = getattr(w, "logprob", None)
            conf = math.exp(lp) if isinstance(lp, (int, float)) else 1.0
            conf = max(0.0, min(1.0, conf))
            words.append(ASRWord(word=getattr(w, "text", ""), confidence=conf,
                                 start=getattr(w, "start", 0.0) or 0.0,
                                 end=getattr(w, "end", 0.0) or 0.0))
        conf = sum(w.confidence for w in words) / len(words) if words else 1.0
        return ASRResult(text=getattr(resp, "text", "") or "",
                         confidence=float(conf), words=words,
                         provider=self.name, raw=resp)

    def transcribe_file(self, path: str, **kwargs: Any) -> ASRResult:
        with open(path, "rb") as fh:
            audio = fh.read()
        resp = self._client.speech_to_text.convert(
            model_id=self.model_id, file=audio, **self._extra(), **kwargs)
        return self._parse(resp)

    def transcribe_url(self, url: str, **kwargs: Any) -> ASRResult:
        resp = self._client.speech_to_text.convert(
            model_id=self.model_id, source_url=url, **self._extra(), **kwargs)
        return self._parse(resp)
