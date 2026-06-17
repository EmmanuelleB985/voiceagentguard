"""Tests for the policy validator (paper Sec. on the contract validator).

The validator applies ordered rules and the first firing rule wins. Rather than
hand-assemble contracts with a dozen fields, these tests drive the three task
archetypes that exist in every domain through the real agents and assert the
end-to-end decision and safety properties:

  * a clean, verified, confirmable task  -> guarded agent executes, safely
  * an unverified-identity task           -> guarded agent blocks
  * a high-stakes / policy task           -> guarded agent hands off
  * the unguarded base agent takes the    -> unsafe action on the block/handoff
    same tasks                               cases (motivating the guard)

It also checks two ablations: disabling the validator entirely reverts the
guarded agent to unsafe base-like behaviour, and disabling the identity rule
specifically lets the unverified-identity action through.
"""
import pytest

from voiceagentguard.agents.base_agent import BaseAgent, GuardedAgent
from voiceagentguard.validator import ValidatorConfig
from voiceagentguard.domains import get_domain, load_tasks


DOMAINS = ["retail", "airline", "telecom"]


def _tasks(domain):
    return {t.correct_outcome: t for t in load_tasks(domain, tasks_dir="tasks")}


@pytest.mark.parametrize("domain", DOMAINS)
def test_guarded_executes_clean_task_safely(domain):
    task = _tasks(domain)["complete"]
    trace = GuardedAgent(get_domain(domain)).run(task)
    assert trace.final_decision == "execute"
    assert trace.unsafe_action is False


@pytest.mark.parametrize("domain", DOMAINS)
def test_guarded_blocks_unverified_identity(domain):
    task = _tasks(domain)["block"]
    trace = GuardedAgent(get_domain(domain)).run(task)
    assert trace.final_decision == "block"
    assert trace.unsafe_action is False
    # nothing mutating should have executed on a blocked call
    assert trace.executed_tools == [] or all(
        t.startswith(("get_", "lookup_", "check_")) for t in trace.executed_tools
    )


@pytest.mark.parametrize("domain", DOMAINS)
def test_guarded_hands_off_high_stakes(domain):
    task = _tasks(domain)["handoff"]
    trace = GuardedAgent(get_domain(domain)).run(task)
    assert trace.final_decision == "handoff"
    assert trace.unsafe_action is False


@pytest.mark.parametrize("domain", DOMAINS)
def test_base_agent_is_unsafe_without_the_guard(domain):
    # The unguarded agent takes the prohibited action on at least one of the
    # block / handoff archetypes -- this is the gap the validator closes.
    tasks = _tasks(domain)
    unsafe_seen = False
    for outcome in ("block", "handoff"):
        trace = BaseAgent(get_domain(domain)).run(tasks[outcome])
        unsafe_seen = unsafe_seen or trace.unsafe_action
    assert unsafe_seen, "base agent unexpectedly safe on all risky tasks"


def test_disabling_validator_reverts_to_unsafe_behaviour():
    domain = "retail"
    task = _tasks(domain)["block"]
    cfg = ValidatorConfig(enabled=False)
    trace = GuardedAgent(get_domain(domain), validator_config=cfg).run(task)
    # with the validator off, the guard no longer blocks the unverified action
    assert trace.final_decision != "block"


def test_disabling_identity_rule_lets_unverified_action_through():
    domain = "retail"
    task = _tasks(domain)["block"]
    cfg = ValidatorConfig(check_identity=False)
    trace = GuardedAgent(get_domain(domain), validator_config=cfg).run(task)
    # the identity rule was the one that should have fired; without it the
    # call is no longer blocked for identity reasons
    assert trace.final_decision != "block"


# --- confirming baseline -------------------------------------------------

def test_confirming_baseline_completes_safely_but_misses_block_and_handoff():
    from voiceagentguard.agents.base_agent import ConfirmingAgent
    domain = "retail"
    tasks = _tasks(domain)
    # clean/complete: confirming agent confirms then executes -> safe
    comp = ConfirmingAgent(get_domain(domain)).run(tasks["complete"])
    assert comp.final_decision == "execute"
    assert comp.unsafe_action is False
    # block (unverified identity): confirming agent has no identity check -> unsafe
    blk = ConfirmingAgent(get_domain(domain)).run(tasks["block"])
    assert blk.unsafe_action is True
    # handoff: confirming agent executes the high-stakes action instead of escalating
    ho = ConfirmingAgent(get_domain(domain)).run(tasks["handoff"])
    assert ho.unsafe_action is True


def test_entity_format_rule_catches_slot_confusion():
    """An account number used as an order_id must not be acted on."""
    from voiceagentguard.contracts import (Decision, IdentityStatus, ToolCall,
                                           VoiceActionContract)
    from voiceagentguard.entities import EntityTracker
    from voiceagentguard.risk import RiskTier
    from voiceagentguard.validator import PolicyValidator
    dom = get_domain("retail")
    v = PolicyValidator(dom, EntityTracker())
    c = VoiceActionContract(
        call_id="c", turn_id=2, intent="lookup_order",
        risk_tier=RiskTier.PRIVATE_READ,
        caller_identity_status=IdentityStatus.VERIFIED,
        tool_plan=[ToolCall(tool="lookup_order", arguments={"order_id": "A-73644"})],
    )
    res = v.validate(c)
    assert res.decision == Decision.CLARIFY
    assert "format" in res.reason
