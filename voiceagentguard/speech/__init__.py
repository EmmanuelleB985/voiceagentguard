"""Speech provider factory."""
from __future__ import annotations

from typing import Any

from .base import STT, TTS, ASRResult, ASRWord


def make_stt(provider: str, **kwargs: Any) -> STT:
    provider = provider.lower()
    if provider == "deepgram":
        from .deepgram_stt import DeepgramSTT
        return DeepgramSTT(**kwargs)
    if provider in ("assemblyai", "assembly", "aai"):
        from .assemblyai_stt import AssemblyAISTT
        return AssemblyAISTT(**kwargs)
    if provider == "openai":
        from .openai_speech import OpenAISTT
        return OpenAISTT(**kwargs)
    if provider in ("elevenlabs", "eleven", "11labs", "scribe"):
        from .elevenlabs_stt import ElevenLabsSTT
        return ElevenLabsSTT(**kwargs)
    raise ValueError(f"unknown STT provider '{provider}'")


def make_tts(provider: str, **kwargs: Any) -> TTS:
    provider = provider.lower()
    if provider in ("elevenlabs", "eleven", "11labs"):
        from .elevenlabs_tts import ElevenLabsTTS
        return ElevenLabsTTS(**kwargs)
    if provider == "openai":
        from .openai_speech import OpenAITTS
        return OpenAITTS(**kwargs)
    raise ValueError(f"unknown TTS provider '{provider}'")


STT_PROVIDERS = ["deepgram", "assemblyai", "openai", "elevenlabs"]
TTS_PROVIDERS = ["elevenlabs", "openai"]

__all__ = [
    "STT", "TTS", "ASRResult", "ASRWord",
    "make_stt", "make_tts", "STT_PROVIDERS", "TTS_PROVIDERS",
]
