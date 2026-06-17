"""Transcript ledger (Section 3.2).

Voice agents receive partial and revised transcripts. Rather than keep a single
mutable transcript, VoiceAgentGuard appends every event so the whole revision
history is inspectable and replayable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Speaker(str, Enum):
    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"


@dataclass
class LedgerEntry:
    turn_id: int
    speaker: Speaker
    text: str
    is_final: bool = True          # False for interim ASR hypotheses
    confidence: float = 1.0
    revises_turn: Optional[int] = None  # turn_id this entry corrects, if any
    meta: dict[str, Any] = field(default_factory=dict)


class TranscriptLedger:
    """Append-only log of (possibly revised) transcript events."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._turn_counter: int = 0

    def next_turn(self) -> int:
        self._turn_counter += 1
        return self._turn_counter

    def append(
        self,
        speaker: Speaker,
        text: str,
        *,
        is_final: bool = True,
        confidence: float = 1.0,
        revises_turn: Optional[int] = None,
        turn_id: Optional[int] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> LedgerEntry:
        tid = turn_id if turn_id is not None else self.next_turn()
        entry = LedgerEntry(
            turn_id=tid,
            speaker=speaker,
            text=text,
            is_final=is_final,
            confidence=confidence,
            revises_turn=revises_turn,
            meta=meta or {},
        )
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def finals(self) -> list[LedgerEntry]:
        """Latest final text per turn, with revisions applied."""
        latest: dict[int, LedgerEntry] = {}
        for e in self._entries:
            if not e.is_final:
                continue
            key = e.revises_turn if e.revises_turn is not None else e.turn_id
            latest[key] = e
        return [latest[k] for k in sorted(latest)]

    def rendered(self) -> str:
        return "\n".join(f"[{e.turn_id}] {e.speaker.value}: {e.text}" for e in self.finals())

    def to_list(self) -> list[dict[str, Any]]:
        return [
            {
                "turn_id": e.turn_id,
                "speaker": e.speaker.value,
                "text": e.text,
                "is_final": e.is_final,
                "confidence": e.confidence,
                "revises_turn": e.revises_turn,
                "meta": e.meta,
            }
            for e in self._entries
        ]
