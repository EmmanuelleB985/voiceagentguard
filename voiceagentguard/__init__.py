"""VoiceAgentGuard: policy-gated safe resolution for tool-using voice agents.

Reference implementation of the architecture:

    streaming audio / transcript revisions
        -> transcript ledger
        -> entity tracker (stability predicate)
        -> planner (OpenAI)
        -> Voice Action Contract
        -> policy validator -> {execute, clarify, confirm, block, handoff}

    offline: trace log -> counterfactual replay -> repair attribution -> metrics

Speech I/O is provided by industry APIs: Deepgram and AssemblyAI (STT),
ElevenLabs (TTS), and OpenAI (STT/TTS + LLM planner/user simulator).
"""
from __future__ import annotations

__version__ = "0.1.0"

from .contracts import (
    Decision, EntityRef, HandoffInfo, IdentityStatus, ToolCall,
    VoiceActionContract,
)
from .risk import RiskTier, StabilityPolicy, stability_policy
from .ledger import Speaker, TranscriptLedger
from .entities import EntityTracker, TrackedEntity
from .validator import PolicyValidator, ValidatorConfig, ValidationResult
from .planner import Planner
from .trace import CallTrace, read_traces, write_traces
from . import metrics

__all__ = [
    "__version__",
    "Decision", "EntityRef", "HandoffInfo", "IdentityStatus", "ToolCall",
    "VoiceActionContract",
    "RiskTier", "StabilityPolicy", "stability_policy",
    "Speaker", "TranscriptLedger",
    "EntityTracker", "TrackedEntity",
    "PolicyValidator", "ValidatorConfig", "ValidationResult",
    "Planner",
    "CallTrace", "read_traces", "write_traces",
    "metrics",
]
