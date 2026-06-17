"""Tests for the entity stability predicate (paper Sec. on entity tracking).

    exec(z_i) = c_i  OR  (q_i >= theta_R  AND  dt_i >= m_R  AND  NOT revised(h_i))

These tests pin the predicate's behaviour tier by tier and check that a
correction both flips ``revised`` and invalidates dependent pending contracts.
"""
from voiceagentguard.entities import EntityTracker
from voiceagentguard.risk import RiskTier, stability_policy


def test_confirmed_entity_is_always_executable():
    # c_i = True short-circuits the predicate regardless of confidence/age.
    tr = EntityTracker()
    tr.observe("order_id", "A1", turn=0, confidence=0.10)  # terrible confidence
    tr.confirm("order_id", turn=0)
    # even the strictest tier passes once confirmed
    assert tr.is_executable("order_id", RiskTier.HIGH_MUTATING, current_turn=0)


def test_missing_entity_is_not_executable():
    tr = EntityTracker()
    assert not tr.is_executable("nope", RiskTier.READ_ONLY, current_turn=5)


def test_low_confidence_blocks_high_risk_but_age_and_revision_ok():
    tr = EntityTracker()
    # confidence 0.85 >= 0.80 (low-mutating) but < 0.92 (high-mutating)
    tr.observe("amount", 500, turn=0, confidence=0.85)
    # advance enough turns to satisfy m_R for both mutating tiers (m_R = 1)
    assert tr.is_executable("amount", RiskTier.LOW_MUTATING, current_turn=2)
    assert not tr.is_executable("amount", RiskTier.HIGH_MUTATING, current_turn=2)


def test_too_young_fails_mutating_tiers():
    tr = EntityTracker()
    # high confidence, but observed on the same turn we try to execute (dt = 0)
    tr.observe("addr", "12 Oak St", turn=3, confidence=0.99)
    pol = stability_policy(RiskTier.LOW_MUTATING)
    assert pol.min_age_turns == 1
    assert not tr.is_executable("addr", RiskTier.LOW_MUTATING, current_turn=3)  # dt=0
    assert tr.is_executable("addr", RiskTier.LOW_MUTATING, current_turn=4)      # dt=1


def test_read_only_tier_has_no_age_requirement():
    tr = EntityTracker()
    tr.observe("q", "balance", turn=7, confidence=0.60)  # >= 0.50 read-only floor
    # m_R = 0 for read-only, so same-turn execution is fine
    assert tr.is_executable("q", RiskTier.READ_ONLY, current_turn=7)


def test_correction_marks_entity_revised_and_blocks_until_reconfirmed():
    tr = EntityTracker()
    tr.observe("order_id", "A1", turn=0, confidence=0.99)
    # a correction: distinct new value for the same slot
    tr.observe("order_id", "A2", turn=1, confidence=0.99)
    ent = tr.get("order_id")
    assert ent.revised is True
    assert ent.value == "A2"
    # revised entities fail the predicate even with high confidence + age
    assert not tr.is_executable("order_id", RiskTier.HIGH_MUTATING, current_turn=5)
    # re-confirmation overrides the revised flag
    tr.confirm("order_id", turn=6)
    assert tr.is_executable("order_id", RiskTier.HIGH_MUTATING, current_turn=6)


def test_correction_invalidates_pending_contract():
    tr = EntityTracker()
    tr.observe("amount", 100, turn=0, confidence=0.99)
    tr.register_pending("contract-7", {"amount"})
    assert not tr.is_invalidated("contract-7")
    # correcting an entity the contract depends on invalidates it
    tr.observe("amount", 250, turn=1, confidence=0.99)
    assert tr.is_invalidated("contract-7")


def test_higher_risk_tier_demands_higher_confidence():
    # theta_R is monotone non-decreasing in risk.
    tiers = [
        RiskTier.READ_ONLY,
        RiskTier.PRIVATE_READ,
        RiskTier.LOW_MUTATING,
        RiskTier.HIGH_MUTATING,
    ]
    thetas = [stability_policy(t).min_confidence for t in tiers]
    assert thetas == sorted(thetas)
    assert thetas[0] < thetas[-1]
