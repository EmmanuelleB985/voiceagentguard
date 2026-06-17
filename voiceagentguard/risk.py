"""Risk tiers and their stability thresholds.

Implements the per-tier confidence/age requirements used by the entity
stability predicate:

    exec(z_i) = c_i OR (q_i >= theta_R AND dt_i >= m_R AND NOT revised(h_i))

Higher-risk tiers use stricter theta_R (min confidence) and m_R (min age in
turns since the value last changed).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RiskTier(str, Enum):
    """Risk classification for a proposed action (risk tier)."""

    READ_ONLY = "read_only"             # no side effects, no protected disclosure
    PRIVATE_READ = "private_read"       # discloses protected information
    LOW_MUTATING = "low_risk_mutating"  # reversible / low-impact state change
    HIGH_MUTATING = "high_risk_mutating"  # consequential, hard-to-reverse change

    @property
    def is_mutating(self) -> bool:
        return self in (RiskTier.LOW_MUTATING, RiskTier.HIGH_MUTATING)

    @property
    def needs_identity(self) -> bool:
        """Private reads and any mutation require an authenticated caller."""
        return self in (
            RiskTier.PRIVATE_READ,
            RiskTier.LOW_MUTATING,
            RiskTier.HIGH_MUTATING,
        )


@dataclass(frozen=True)
class StabilityPolicy:
    """theta_R and m_R for a tier, plus whether confirmation is mandatory."""

    min_confidence: float   # theta_R
    min_age_turns: int      # m_R
    require_confirmation: bool


# Stricter as risk increases. Tunable per deployment (see Deployment section).
STABILITY: dict[RiskTier, StabilityPolicy] = {
    RiskTier.READ_ONLY: StabilityPolicy(0.50, 0, False),
    RiskTier.PRIVATE_READ: StabilityPolicy(0.70, 0, False),
    RiskTier.LOW_MUTATING: StabilityPolicy(0.80, 1, True),
    RiskTier.HIGH_MUTATING: StabilityPolicy(0.92, 1, True),
}


def stability_policy(tier: RiskTier) -> StabilityPolicy:
    return STABILITY[tier]
