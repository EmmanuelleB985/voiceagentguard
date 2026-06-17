"""AssemblyAI speech-to-text adapter.

    import assemblyai as aai
    aai.settings.api_key = ...
    transcript = aai.Transcriber().transcribe(path_or_url)
"""
from __future__ import annotations

import os
from typing import Any

from .base import STT, ASRResult, ASRWord


class AssemblyAISTT(STT):
    name = "assemblyai"

    def __init__(self, api_key: str | None = None,
                 speech_model: str | None = "universal-3-pro",
                 language_code: str | None = "en") -> None:
        key = api_key or os.environ.get("ASSEMBLYAI_API_KEY")
        if not key:
            raise RuntimeError("set ASSEMBLYAI_API_KEY or pass api_key=")
        try:
            import assemblyai as aai  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install assemblyai") from e
        aai.settings.api_key = key
        self._aai = aai
        # Pin the language so the multilingual model does NOT attempt language
        # detection, which hard-errors on short/quiet clips
        # ("language_detection cannot be performed on files with no spoken audio").
        base = {}
        if language_code:
            base["language_code"] = language_code
        cfg = None
        if speech_model:
            # Current API: speech_models=[...]; the old speech_model= is rejected.
            try:
                cfg = aai.TranscriptionConfig(speech_models=[speech_model], **base)
            except TypeError:
                try:
                    cfg = aai.TranscriptionConfig(
                        speech_model=aai.SpeechModel(speech_model), **base)
                except Exception:
                    cfg = aai.TranscriptionConfig(**base)
        elif base:
            cfg = aai.TranscriptionConfig(**base)
        self._transcriber = aai.Transcriber(config=cfg)

    def _parse(self, transcript: Any) -> ASRResult:
        aai = self._aai
        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI error: {transcript.error}")
        words = [
            ASRWord(
                word=w.text,
                confidence=getattr(w, "confidence", 1.0),
                start=getattr(w, "start", 0) / 1000.0,
                end=getattr(w, "end", 0) / 1000.0,
            )
            for w in (getattr(transcript, "words", None) or [])
        ]
        conf = getattr(transcript, "confidence", None)
        if conf is None and words:
            conf = sum(w.confidence for w in words) / len(words)
        return ASRResult(
            text=transcript.text or "",
            confidence=float(conf if conf is not None else 1.0),
            words=words,
            provider=self.name,
            raw=transcript,
        )

    def transcribe_file(self, path: str, **kwargs: Any) -> ASRResult:
        return self._parse(self._transcriber.transcribe(path))

    def transcribe_url(self, url: str, **kwargs: Any) -> ASRResult:
        return self._parse(self._transcriber.transcribe(url))
