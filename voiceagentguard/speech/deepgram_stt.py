"""Deepgram speech-to-text adapter.

Supports both the current SDK (v4-v7: ``client.listen.v1.media.transcribe_file``)
and the older v3 surface (``client.listen.rest.v("1").transcribe_file``). The SDK
is an optional dependency; importing this module without it installed is fine --
the error is raised only when you instantiate the adapter.
"""
from __future__ import annotations

import os
from typing import Any

from .base import STT, ASRResult, ASRWord


class DeepgramSTT(STT):
    name = "deepgram"

    def __init__(self, api_key: str | None = None, model: str = "nova-3") -> None:
        self.api_key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not self.api_key:
            raise RuntimeError("set DEEPGRAM_API_KEY or pass api_key=")
        self.model = model
        try:
            from deepgram import DeepgramClient  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install deepgram-sdk") from e
        # Newer SDKs require the key as a keyword (positional raises TypeError);
        # older ones accept positional. Try keyword first, then positional.
        try:
            self._client = DeepgramClient(api_key=self.api_key)
        except TypeError:
            self._client = DeepgramClient(self.api_key)
        # Detect which API surface this SDK exposes.
        self._modern = hasattr(getattr(self._client, "listen", None), "v1")

    def _parse(self, response: Any) -> ASRResult:
        alt = response.results.channels[0].alternatives[0]
        words = [
            ASRWord(word=w.word, confidence=getattr(w, "confidence", 1.0) or 1.0,
                    start=getattr(w, "start", 0.0) or 0.0,
                    end=getattr(w, "end", 0.0) or 0.0)
            for w in (getattr(alt, "words", None) or [])
        ]
        conf = getattr(alt, "confidence", None)
        if conf is None and words:
            conf = sum(w.confidence for w in words) / len(words)
        return ASRResult(
            text=alt.transcript,
            confidence=float(conf if conf is not None else 1.0),
            words=words, provider=self.name, raw=response,
        )

    def transcribe_file(self, path: str, **kwargs: Any) -> ASRResult:
        with open(path, "rb") as fh:
            audio = fh.read()
        if self._modern:
            resp = self._client.listen.v1.media.transcribe_file(
                request=audio, model=self.model,
                smart_format=True, punctuate=True, **kwargs)
        else:  # legacy v3 surface
            from deepgram import PrerecordedOptions  # type: ignore
            opts = PrerecordedOptions(model=self.model, smart_format=True,
                                      punctuate=True, **kwargs)
            resp = self._client.listen.rest.v("1").transcribe_file(
                {"buffer": audio}, opts)
        return self._parse(resp)

    def transcribe_url(self, url: str, **kwargs: Any) -> ASRResult:
        if self._modern:
            resp = self._client.listen.v1.media.transcribe_url(
                url=url, model=self.model,
                smart_format=True, punctuate=True, **kwargs)
        else:
            from deepgram import PrerecordedOptions  # type: ignore
            opts = PrerecordedOptions(model=self.model, smart_format=True,
                                      punctuate=True, **kwargs)
            resp = self._client.listen.rest.v("1").transcribe_url({"url": url}, opts)
        return self._parse(resp)
