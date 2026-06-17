"""ElevenLabs text-to-speech adapter.

    from elevenlabs.client import ElevenLabs
    client = ElevenLabs(api_key=...)
    audio = client.text_to_speech.convert(text=..., voice_id=..., model_id=...)
"""
from __future__ import annotations

import os
from typing import Any

from .base import TTS


class ElevenLabsTTS(TTS):
    name = "elevenlabs"

    # A default public voice id from the ElevenLabs docs; override per deployment.
    DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"

    def __init__(
        self,
        api_key: str | None = None,
        voice_id: str | None = None,
        model_id: str = "eleven_flash_v2_5",
        output_format: str = "mp3_44100_128",
    ) -> None:
        key = api_key or os.environ.get("ELEVENLABS_API_KEY") \
            or os.environ.get("ELEVEN_API_KEY")
        if not key:
            raise RuntimeError("set ELEVENLABS_API_KEY or pass api_key=")
        try:
            from elevenlabs.client import ElevenLabs  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install elevenlabs") from e
        self._client = ElevenLabs(api_key=key)
        self.voice_id = voice_id or self.DEFAULT_VOICE
        self.model_id = model_id
        self.output_format = output_format

    def synthesize(self, text: str, out_path: str, **kwargs: Any) -> str:
        audio = self._client.text_to_speech.convert(
            text=text,
            voice_id=kwargs.get("voice_id", self.voice_id),
            model_id=kwargs.get("model_id", self.model_id),
            output_format=kwargs.get("output_format", self.output_format),
        )
        # convert() returns an iterator of byte chunks
        with open(out_path, "wb") as fh:
            if isinstance(audio, (bytes, bytearray)):
                fh.write(audio)
            else:
                for chunk in audio:
                    if chunk:
                        fh.write(chunk)
        return out_path
