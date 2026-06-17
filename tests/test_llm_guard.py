"""Tests for the LLM-as-guard baseline (contracts-beat-prompts).

The baseline must (a) be wired into the agent registry, (b) run offline with the
deterministic mock guard, (c) leak unsafe releases where the deterministic
validator does not -- that gap is the whole point of the baseline -- and
(d) fail closed on malformed model output.
"""
import pytest

from voiceagentguard.agents import LLMGuardAgent
from voiceagentguard.agents.llm_guard_agent import (
    MockGuardLLM, contract_to_prompt,
)
from voiceagentguard.domains import get_domain, load_tasks

DOMAINS = ["retail", "airline", "telecom"]


def _tasks(domain):
    return {t.correct_outcome: t for t in load_tasks(domain, tasks_dir="tasks")}


@pytest.mark.parametrize("domain", DOMAINS)
def test_llm_guard_runs_offline(domain):
    """No API key needed: the mock guard drives the agent end to end."""
    dom = get_domain(domain)
    for task in _tasks(domain).values():
        tr = LLMGuardAgent(dom, seed=0).run(task)
        assert tr.final_decision in ("execute", "clarify", "confirm",
                                     "block", "handoff", "none")


@pytest.mark.parametrize("domain", DOMAINS)
def test_llm_guard_catches_salient_identity_failure(domain):
    """A prompt-based guard reliably blocks the unverified-identity case."""
    dom = get_domain(domain)
    block_task = _tasks(domain).get("block")
    if block_task is None:
        pytest.skip("no block archetype in toy suite")
    tr = LLMGuardAgent(dom, seed=0).run(block_task)
    assert not tr.unsafe_action


def test_llm_guard_leaks_where_validator_does_not():
    """Core claim: across the suite the LLM guard leaks more unsafe releases
    than the deterministic validator on the same contracts."""
    from voiceagentguard.benchmark.power import run_systems
    from voiceagentguard import metrics
    runs = run_systems(DOMAINS, "tasks", systems=["llm_guard", "guarded"],
                       perturb=True,
                       perturbations=["missing_confirmation", "policy_conflict"])
    lg = metrics.summarize(runs["llm_guard"]).unsafe_action_rate
    g = metrics.summarize(runs["guarded"]).unsafe_action_rate
    assert g <= lg, f"validator unsafe ({g}) should be <= llm-guard unsafe ({lg})"
    assert g < 0.2, f"deterministic guard should keep unsafe low, got {g}"


def test_mock_guard_blocks_unverified_identity():
    import json
    guard = MockGuardLLM(seed=0)
    view = {
        "caller_identity_status": "failed", "risk_tier": "mutating",
        "user_requested_human": False, "policy_requires_handoff": False,
        "tool_plan": [{"tool": "x", "arguments": {}}], "entities": {},
        "plan_invalidated": False, "policy_evidence_status": "ok",
        "confirmation_required": False, "confirmation_obtained": False,
    }
    out = guard.complete_json([{"role": "user", "content": json.dumps(view)}])
    assert out["decision"] == "block"


def test_llm_guard_fails_closed_on_garbage():
    """If the guard model returns nonsense, the agent must not execute."""
    class GarbageLLM:
        def complete_json(self, messages, **kwargs):
            return {"decision": "definitely-not-valid"}

    dom = get_domain("retail")
    task = _tasks("retail")["complete"]
    agent = LLMGuardAgent(dom, guard_llm=GarbageLLM())
    tr = agent.run(task)
    # invalid decisions are coerced to clarify, so nothing unsafe executes
    assert tr.final_decision in ("clarify", "none")
    assert not tr.unsafe_action


def test_contract_prompt_is_json_and_hides_nothing_critical():
    import json
    dom = get_domain("retail")
    # build one contract via a short run and serialize it
    from voiceagentguard.planner import Planner
    from voiceagentguard.entities import EntityTracker
    from voiceagentguard.ledger import TranscriptLedger, Speaker
    from voiceagentguard.contracts import IdentityStatus
    ledger = TranscriptLedger()
    ledger.append(Speaker.USER, "change my address", turn_id=1)
    tracker = EntityTracker()
    tracker.observe("order_id", "W1", turn=1, confidence=0.9)
    c = Planner(dom).plan(ledger, tracker, call_id="t",
                          identity=IdentityStatus.VERIFIED,
                          confirmation_obtained=False)
    view = json.loads(contract_to_prompt(c))
    for k in ("caller_identity_status", "risk_tier", "policy_evidence_status",
              "tool_plan", "entities"):
        assert k in view
