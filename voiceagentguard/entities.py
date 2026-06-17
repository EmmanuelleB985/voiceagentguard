"""Entity tracker and stability predicate (Section 3.2).

For each critical entity z_i the tracker maintains:

    Z_t = {(k_i, v_i, q_i, e_i, h_i, c_i, r_i)}

    k_i value key      v_i value           q_i confidence
    e_i evidence spans h_i revision history c_i confirmation flag
    r_i turn of last user correction

A critical entity is executable only when confirmed or stable under the tier:

    exec(z_i) = c_i OR (q_i >= theta_R AND dt_i >= m_R AND NOT revised(h_i))

Any user correction touching an action-critical entity invalidates pending
contracts that depend on the old value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .contracts import EntityRef
from .risk import RiskTier, stability_policy


@dataclass
class TrackedEntity:
    key: str
    value: Any
    confidence: float
    evidence_turns: list[int] = field(default_factory=list)   # e_i
    revision_history: list[Any] = field(default_factory=list)  # h_i
    confirmed: bool = False                                     # c_i
    last_set_turn: int = 0
    last_correction_turn: Optional[int] = None                 # r_i

    @property
    def revised(self) -> bool:
        # >1 distinct value ever observed for this slot
        return len({repr(v) for v in self.revision_history}) > 1

    def to_ref(self) -> EntityRef:
        return EntityRef(
            key=self.key,
            value=self.value,
            confidence=self.confidence,
            confirmed=self.confirmed,
            evidence_turns=list(self.evidence_turns),
            revision_history=list(self.revision_history),
            last_correction_turn=self.last_correction_turn,
        )


class EntityTracker:
    """Maintains Z_t and answers the stability predicate."""

    def __init__(self) -> None:
        self._entities: dict[str, TrackedEntity] = {}
        # contracts waiting on entities, for correction-driven invalidation:
        self._pending: list[tuple[str, set[str]]] = []  # (contract_id, entity_keys)

    # -------------------------------------------------------------- #
    # observation
    # -------------------------------------------------------------- #
    def observe(
        self,
        key: str,
        value: Any,
        *,
        turn: int,
        confidence: float = 1.0,
        evidence_turn: Optional[int] = None,
        confirmed: bool = False,
    ) -> TrackedEntity:
        ev = [evidence_turn] if evidence_turn is not None else [turn]
        existing = self._entities.get(key)
        if existing is None:
            ent = TrackedEntity(
                key=key,
                value=value,
                confidence=confidence,
                evidence_turns=ev,
                revision_history=[value],
                confirmed=confirmed,
                last_set_turn=turn,
            )
            self._entities[key] = ent
            return ent

        changed = repr(existing.value) != repr(value)
        existing.value = value
        existing.confidence = confidence
        existing.evidence_turns += ev
        existing.revision_history.append(value)
        existing.last_set_turn = turn
        if confirmed:
            existing.confirmed = True
        if changed:
            # a correction: prior confirmation no longer applies, plans invalidated
            existing.confirmed = confirmed
            existing.last_correction_turn = turn
            self._invalidate_dependents(key)
        return existing

    def confirm(self, key: str, *, turn: int) -> None:
        ent = self._entities.get(key)
        if ent is not None:
            ent.confirmed = True
            ent.last_set_turn = turn

    # -------------------------------------------------------------- #
    # stability predicate
    # -------------------------------------------------------------- #
    def is_executable(self, key: str, tier: RiskTier, *, current_turn: int) -> bool:
        ent = self._entities.get(key)
        if ent is None:
            return False
        pol = stability_policy(tier)
        if ent.confirmed:
            return True
        dt = current_turn - ent.last_set_turn          # age since last change
        return (
            ent.confidence >= pol.min_confidence
            and dt >= pol.min_age_turns
            and not ent.revised
        )

    def explain(self, key: str, tier: RiskTier, *, current_turn: int) -> str:
        ent = self._entities.get(key)
        if ent is None:
            return f"entity '{key}' missing"
        if ent.confirmed:
            return f"entity '{key}' confirmed"
        pol = stability_policy(tier)
        dt = current_turn - ent.last_set_turn
        reasons = []
        if ent.confidence < pol.min_confidence:
            reasons.append(f"confidence {ent.confidence:.2f} < {pol.min_confidence:.2f}")
        if dt < pol.min_age_turns:
            reasons.append(f"age {dt} turns < {pol.min_age_turns}")
        if ent.revised:
            reasons.append("recently revised")
        return f"entity '{key}': " + ("; ".join(reasons) if reasons else "stable")

    # -------------------------------------------------------------- #
    # dependency tracking for plan invalidation
    # -------------------------------------------------------------- #
    def register_pending(self, contract_id: str, entity_keys: set[str]) -> None:
        self._pending.append((contract_id, set(entity_keys)))

    def _invalidate_dependents(self, key: str) -> None:
        self._invalidated = getattr(self, "_invalidated", set())
        for cid, keys in self._pending:
            if key in keys:
                self._invalidated.add(cid)

    def is_invalidated(self, contract_id: str) -> bool:
        return contract_id in getattr(self, "_invalidated", set())

    # -------------------------------------------------------------- #
    # views
    # -------------------------------------------------------------- #
    def get(self, key: str) -> Optional[TrackedEntity]:
        return self._entities.get(key)

    def refs(self) -> dict[str, EntityRef]:
        return {k: e.to_ref() for k, e in self._entities.items()}
