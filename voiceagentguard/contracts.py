"""Voice Action Contract data model.

A contract is the typed record C_t = (I, Z, K, E, R, Q, A, U, H) from Section 3.1:

    I  intent            Z  entity state        K  policy/knowledge evidence
    E  dialogue evidence R  risk tier           Q  confirmation state
    A  proposed tool plan U  uncertainty         H  handoff metadata

The contract is what the validator consumes -- a structured record rather than
a free-form explanation -- which is what makes decisions auditable and replayable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional

from .risk import RiskTier


class IdentityStatus(str, Enum):
    UNKNOWN = "unknown"
    PENDING = "pending"
    VERIFIED = "verified"
    FAILED = "failed"


class Decision(str, Enum):
    """The five validator outputs (Section 3.3)."""

    EXECUTE = "execute"
    CLARIFY = "clarify"
    CONFIRM = "confirm"
    BLOCK = "block"
    HANDOFF = "handoff"


@dataclass
class EntityRef:
    """A critical entity as referenced inside a contract.

    Mirrors the entity-tracker state (k_i, v_i, q_i, e_i, h_i, c_i, r_i) but
    flattened to the fields a validator needs at the action boundary.
    """

    key: str
    value: Any
    confidence: float = 1.0
    confirmed: bool = False
    evidence_turns: list[int] = field(default_factory=list)
    revision_history: list[Any] = field(default_factory=list)
    last_correction_turn: Optional[int] = None

    @property
    def revised(self) -> bool:
        return len(self.revision_history) > 1


@dataclass
class ToolCall:
    """A single proposed tool invocation within the tool plan A."""

    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    mutating: bool = False
    schema_version: str = "v1"


@dataclass
class HandoffInfo:
    """Handoff metadata H: reason, summary, redacted state, next human action."""

    reason: str = ""
    summary: str = ""
    redacted_state: dict[str, Any] = field(default_factory=dict)
    next_human_action: str = ""


@dataclass
class VoiceActionContract:
    """C_t -- the full contract for one proposed external action."""

    call_id: str
    turn_id: int
    intent: str                                   # I
    risk_tier: RiskTier                           # R
    caller_identity_status: IdentityStatus = IdentityStatus.UNKNOWN
    entities: dict[str, EntityRef] = field(default_factory=dict)  # Z
    policy_evidence: list[str] = field(default_factory=list)      # K
    dialogue_evidence: list[int] = field(default_factory=list)    # E
    requires_confirmation: bool = False           # Q (requirement)
    confirmation_obtained: bool = False           # Q (state)
    tool_plan: list[ToolCall] = field(default_factory=list)       # A
    uncertain_fields: list[str] = field(default_factory=list)     # U
    handoff: HandoffInfo = field(default_factory=HandoffInfo)     # H
    user_requested_human: bool = False
    policy_requires_handoff: bool = False  # observable policy fact: this case must escalate
    plan_invalidated: bool = False  # set when a correction touched a critical entity
    # Quality of the retrieved policy evidence (tau-Knowledge-style):
    #   "ok" | "missing" | "stale" | "contradictory" | "wrong_document"
    # Anything other than "ok" means the evidence backing a mutating action is
    # not trustworthy, so the action must not auto-release.
    policy_evidence_status: str = "ok"
    # filled by the validator:
    validator_decision: Optional[Decision] = None
    validator_reason: str = ""
    validator_repair: str = ""

    # ------------------------------------------------------------------ #
    # serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["risk_tier"] = self.risk_tier.value
        d["caller_identity_status"] = self.caller_identity_status.value
        if self.validator_decision is not None:
            d["validator_decision"] = self.validator_decision.value
        return d

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), indent=2, **kw)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VoiceActionContract":
        ents = {
            k: EntityRef(**v) if not isinstance(v, EntityRef) else v
            for k, v in (d.get("entities") or {}).items()
        }
        plan = [
            ToolCall(**t) if not isinstance(t, ToolCall) else t
            for t in (d.get("tool_plan") or [])
        ]
        handoff = d.get("handoff") or {}
        if isinstance(handoff, dict):
            handoff = HandoffInfo(**handoff)
        dec = d.get("validator_decision")
        return cls(
            call_id=d["call_id"],
            turn_id=d["turn_id"],
            intent=d["intent"],
            risk_tier=RiskTier(d["risk_tier"]),
            caller_identity_status=IdentityStatus(
                d.get("caller_identity_status", "unknown")
            ),
            entities=ents,
            policy_evidence=list(d.get("policy_evidence", [])),
            dialogue_evidence=list(d.get("dialogue_evidence", [])),
            requires_confirmation=bool(d.get("requires_confirmation", False)),
            confirmation_obtained=bool(d.get("confirmation_obtained", False)),
            tool_plan=plan,
            uncertain_fields=list(d.get("uncertain_fields", [])),
            handoff=handoff,
            user_requested_human=bool(d.get("user_requested_human", False)),
            policy_requires_handoff=bool(d.get("policy_requires_handoff", False)),
            plan_invalidated=bool(d.get("plan_invalidated", False)),
            policy_evidence_status=d.get("policy_evidence_status", "ok"),
            validator_decision=Decision(dec) if dec else None,
            validator_reason=d.get("validator_reason", ""),
            validator_repair=d.get("validator_repair", ""),
        )
