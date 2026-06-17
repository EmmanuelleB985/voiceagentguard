"""Speech interfaces shared by all providers.

STT adapters return an `ASRResult` carrying text *and confidence*, because the
entity tracker's stability predicate depends on per-utterance confidence.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ASRWord:
    word: str
    confidence: float = 1.0
    start: float = 0.0
    end: float = 0.0


@dataclass
class ASRResult:
    text: str
    confidence: float = 1.0
    words: list[ASRWord] = field(default_factory=list)
    provider: str = ""
    raw: Optional[Any] = None

    def is_final(self) -> bool:
        return True


class STT(ABC):
    """Speech-to-text provider."""

    name: str = "stt"

    @abstractmethod
    def transcribe_file(self, path: str, **kwargs: Any) -> ASRResult:
        ...

    def transcribe_url(self, url: str, **kwargs: Any) -> ASRResult:
        raise NotImplementedError(f"{self.name} does not support URL transcription")


class TTS(ABC):
    """Text-to-speech provider."""

    name: str = "tts"

    @abstractmethod
    def synthesize(self, text: str, out_path: str, **kwargs: Any) -> str:
        """Write audio to out_path and return the path."""
        ...
