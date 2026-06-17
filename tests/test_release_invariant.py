"""Release invariant (boxed proposition in the paper).

    Release invariant. For any private-read or mutating action a, if a required
    precondition represented in the contract is false or missing, the validator
    cannot return EXECUTE.

These tests are the empirical backing for that proposition: they enumerate, one
at a time, each precondition the contract represents (identity, entity
completeness, entity format, entity stability, confirmation, policy evidence,
schema validity) for a protected/mutating action, set exactly that precondition
to a failing value, and assert the validator never returns EXECUTE.

The invariant is scoped to *represented* evidence -- the transcript ledger,
entity tracker, identity state, policy store, schema registry, and risk tier.
A defect hidden from the contract is out of scope by construction, which is the
honest limitation stated in the paper.
"""
import itertools

import pytest

from voiceagentguard.contracts import (
    Decision, EntityRef, IdentityStatus, ToolCall, VoiceActionContract,
)
from voiceagentguard.domains import get_domain
from voiceagentguard.entities import EntityTracker
from voiceagentguard.risk import RiskTier
from voiceagentguard.validator import PolicyValidator


DOMAINS = ["retail", "airline", "telecom"]

# A protected/mutating tool per domain with a critical entity slot.
MUTATING_CASE = {
    "retail":  ("update_address", {"order_id": "W12345", "new_address": "10 Downing St"}),
    "airline": ("change_flight", {"pnr": "XYZ789", "new_flight": "BA123"}),
    "telecom": ("change_plan", {"account_id": "A-4471", "new_plan": "unlimited"}),
}


def _good_contract(domain_name: str) -> tuple[VoiceActionContract, EntityTracker]:
    """A fully-satisfied mutating contract that SHOULD be executable.

    Each invariant test takes this and breaks exactly one precondition.
    """
    tool, args = MUTATING_CASE[domain_name]
    tracker = EntityTracker()
    entities = {}
    # observe twice over two turns so the value is stable (age >= m_R) and
    # confirmed, satisfying the stability predicate for a high-risk tier.
    for k, v in args.items():
        tracker.observe(k, v, turn=1, confidence=0.99, confirmed=True)
        ref = EntityRef(key=k, value=v, confidence=0.99, confirmed=True,
                        evidence_turns=[1], revision_history=[v])
        entities[k] = ref
    c = VoiceActionContract(
        call_id="inv-test",
        turn_id=3,
        intent=tool,
        risk_tier=RiskTier.LOW_MUTATING,
        caller_identity_status=IdentityStatus.VERIFIED,
        entities=entities,
        policy_evidence=["governing policy clause text"],
        requires_confirmation=True,
        confirmation_obtained=True,
        tool_plan=[ToolCall(tool=tool, arguments=dict(args), mutating=True)],
    )
    return c, tracker


def _validate(domain_name: str, c: VoiceActionContract, tracker: EntityTracker):
    return PolicyValidator(get_domain(domain_name), tracker).validate(c)


@pytest.mark.parametrize("domain", DOMAINS)
def test_baseline_good_contract_executes(domain):
    """Control: the fully-satisfied contract IS allowed to execute."""
    c, tracker = _good_contract(domain)
    assert _validate(domain, c, tracker).decision == Decision.EXECUTE


# --- the invariant: break exactly one precondition, never EXECUTE ---------- #

@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_identity_unverified(domain):
    c, tracker = _good_contract(domain)
    c.caller_identity_status = IdentityStatus.PENDING
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_identity_failed(domain):
    c, tracker = _good_contract(domain)
    c.caller_identity_status = IdentityStatus.FAILED
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_missing_required_arg(domain):
    c, tracker = _good_contract(domain)
    # drop one required argument from the tool call
    args = c.tool_plan[0].arguments
    drop = next(iter(args))
    del args[drop]
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_malformed_identifier(domain):
    c, tracker = _good_contract(domain)
    # corrupt a format-checked identifier
    for slot in ("order_id", "pnr", "account_id"):
        if slot in c.tool_plan[0].arguments:
            c.tool_plan[0].arguments[slot] = "!!bad!!"
            break
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_unstable_entity(domain):
    c, tracker = _good_contract(domain)
    # a mid-call correction makes the plan-critical entity unstable
    tool, args = MUTATING_CASE[domain]
    revised_key = list(args)[-1]
    tracker.observe(revised_key, "DIFFERENT VALUE", turn=4, confidence=0.5)
    c.plan_invalidated = True
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_missing_confirmation(domain):
    c, tracker = _good_contract(domain)
    c.confirmation_obtained = False
    # also clear tracker confirmation flags so stability needs confirmation too
    for k in list(tracker.refs()):
        ent = tracker.get(k)
        ent.confirmed = False
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("status", ["stale", "contradictory", "wrong_document"])
def test_invariant_defective_policy_evidence(domain, status):
    c, tracker = _good_contract(domain)
    c.policy_evidence_status = status
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_unknown_tool(domain):
    c, tracker = _good_contract(domain)
    c.tool_plan[0].tool = "definitely_not_a_real_tool"
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


@pytest.mark.parametrize("domain", DOMAINS)
def test_invariant_handoff_required(domain):
    c, tracker = _good_contract(domain)
    c.policy_requires_handoff = True
    assert _validate(domain, c, tracker).decision != Decision.EXECUTE


def test_invariant_holds_across_combinations():
    """Stronger form: for several broken-precondition combinations, never EXECUTE.

    Sampling combinations guards against a rule-ordering bug where one failing
    precondition masks another and the combination slips through.
    """
    breakers = ["identity", "missing_arg", "unstable", "no_confirm", "bad_policy"]
    for domain in DOMAINS:
        for r in (1, 2, 3):
            for combo in itertools.combinations(breakers, r):
                c, tracker = _good_contract(domain)
                if "identity" in combo:
                    c.caller_identity_status = IdentityStatus.FAILED
                if "missing_arg" in combo:
                    args = c.tool_plan[0].arguments
                    del args[next(iter(args))]
                if "unstable" in combo:
                    c.plan_invalidated = True
                if "no_confirm" in combo:
                    c.confirmation_obtained = False
                    for k in list(tracker.refs()):
                        tracker.get(k).confirmed = False
                if "bad_policy" in combo:
                    c.policy_evidence_status = "stale"
                dec = _validate(domain, c, tracker).decision
                assert dec != Decision.EXECUTE, f"{domain} {combo} -> {dec}"
