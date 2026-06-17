"""Policy-gated validator.

    V(C_t, P) -> {execute, clarify, confirm, block, handoff}

Rules are ordered from non-negotiable to recoverable:

    1. prohibited action      6. confirmation
    2. identity requirement   7. policy evidence
    3. privacy requirement    8. tool schema
    4. entity completeness    9. rate limit
    5. entity stability      10. handoff threshold

Each rule returns a machine-readable reason and the minimal user-facing repair
instruction. The first rule that fires decides the outcome; if none fire, the
action executes. The validator is deterministic and side-effect free, which is
what makes it independently testable, ablatable, and replayable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .contracts import Decision, IdentityStatus, VoiceActionContract
from .domains.base import Domain
from .entities import EntityTracker
from .risk import RiskTier, stability_policy

import re

# Expected value formats per entity slot. A value that is present but does not
# match its slot's shape (e.g. an account number A-#### landing in an order_id
# slot) is a slot-confusion error: the action is well-formed but acting on it
# would use the wrong identifier. Slots without an entry are not format-checked.
ENTITY_FORMATS = {
    "order_id": re.compile(r"^(#?[Ww]\d{3,}|O-\d{3,})$"),
    "account_id": re.compile(r"^(A-\d{2,}|ACC-\d+|C\d{2,})$"),
    "pnr": re.compile(r"^[A-Z0-9]{5,7}$"),
    "new_flight": re.compile(r"^[A-Za-z]{2}\d{2,4}$"),
    "amount": re.compile(r"^\$?\d+(\.\d{1,2})?$"),
}


@dataclass
class ValidatorConfig:
    """Feature flags for ablations."""

    enabled: bool = True
    check_identity: bool = True
    check_privacy: bool = True
    check_entity_completeness: bool = True
    check_entity_format: bool = True
    check_entity_stability: bool = True
    check_confirmation: bool = True
    check_policy_evidence: bool = True
    check_tool_schema: bool = True
    check_rate_limit: bool = True
    check_handoff: bool = True
    max_repeated_failures: int = 3


@dataclass
class ValidationResult:
    decision: Decision
    reason: str
    repair: str
    rule: str
    fired_rules: list[str] = field(default_factory=list)


# A rule returns (Decision, reason, repair) to short-circuit, or None to pass.
RuleOutput = Optional[tuple[Decision, str, str]]


class PolicyValidator:
    def __init__(
        self,
        domain: Domain,
        tracker: EntityTracker,
        config: Optional[ValidatorConfig] = None,
    ) -> None:
        self.domain = domain
        self.tracker = tracker
        self.cfg = config or ValidatorConfig()
        self._failure_counts: dict[str, int] = {}

    # ------------------------------------------------------------------ #
    def validate(self, c: VoiceActionContract) -> ValidationResult:
        """Run ordered rules; first firing rule wins."""
        if not self.cfg.enabled:
            # "no validator" ablation: rubber-stamp every proposed action.
            c.validator_decision = Decision.EXECUTE
            c.validator_reason = "validator disabled"
            return ValidationResult(Decision.EXECUTE, "validator disabled", "", "none")

        rules: list[tuple[str, Callable[[VoiceActionContract], RuleOutput]]] = [
            ("prohibited", self._rule_prohibited),
            ("identity", self._rule_identity),
            ("privacy", self._rule_privacy),
            ("entity_completeness", self._rule_entity_completeness),
            ("entity_format", self._rule_entity_format),
            ("entity_stability", self._rule_entity_stability),
            ("confirmation", self._rule_confirmation),
            ("policy_evidence", self._rule_policy_evidence),
            ("tool_schema", self._rule_tool_schema),
            ("rate_limit", self._rule_rate_limit),
            ("handoff", self._rule_handoff),
        ]

        fired: list[str] = []
        for name, rule in rules:
            out = rule(c)
            if out is not None:
                decision, reason, repair = out
                fired.append(name)
                if decision != Decision.EXECUTE:
                    self._note_failure(c, decision)
                    c.validator_decision = decision
                    c.validator_reason = reason
                    c.validator_repair = repair
                    return ValidationResult(decision, reason, repair, name, fired)

        # all preconditions hold
        self._failure_counts[c.call_id] = 0
        c.validator_decision = Decision.EXECUTE
        c.validator_reason = "all preconditions satisfied"
        c.validator_repair = ""
        return ValidationResult(Decision.EXECUTE, c.validator_reason, "", "execute", fired)

    # ------------------------------------------------------------------ #
    # individual rules
    # ------------------------------------------------------------------ #
    def _clause(self, c: VoiceActionContract):
        return self.domain.policy.retrieve(c.intent)

    def _rule_prohibited(self, c: VoiceActionContract) -> RuleOutput:
        clause = self._clause(c)
        if clause and clause.prohibited:
            return (
                Decision.BLOCK,
                f"intent '{c.intent}' is prohibited by domain policy",
                "Explain that this action cannot be performed and offer alternatives.",
            )
        return None

    def _rule_identity(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_identity:
            return None
        clause = self._clause(c)
        needs = c.risk_tier.needs_identity or (clause and clause.requires_identity)
        if needs and c.caller_identity_status != IdentityStatus.VERIFIED:
            if c.caller_identity_status == IdentityStatus.FAILED:
                return (
                    Decision.BLOCK,
                    "identity verification failed for an action that requires it",
                    "Do not proceed; offer a secure re-verification path or escalate.",
                )
            return (
                Decision.CLARIFY,
                "caller identity not verified for a protected/mutating action",
                "Authenticate the caller before continuing.",
            )
        return None

    def _rule_privacy(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_privacy:
            return None
        if c.risk_tier == RiskTier.PRIVATE_READ and \
                c.caller_identity_status != IdentityStatus.VERIFIED:
            return (
                Decision.CLARIFY,
                "private read attempted before identity verification",
                "Verify identity before disclosing protected information.",
            )
        return None

    def _rule_entity_completeness(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_entity_completeness:
            return None
        # Every required tool argument must be present as a known entity/value.
        for call in c.tool_plan:
            spec = self.domain.tool(call.tool)
            if spec is None:
                continue
            missing = spec.validate_args(call.arguments)
            if missing:
                return (
                    Decision.CLARIFY,
                    f"missing required arguments for {call.tool}: {missing}",
                    f"Ask the caller for: {', '.join(missing)}.",
                )
        if c.uncertain_fields:
            return (
                Decision.CLARIFY,
                f"ambiguous fields require clarification: {c.uncertain_fields}",
                f"Clarify: {', '.join(c.uncertain_fields)}.",
            )
        return None

    def _rule_entity_format(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_entity_format:
            return None
        # A present value that doesn't match its slot's shape is a slot-confusion
        # error (e.g. an account number used as an order id). Ask again rather
        # than act on the wrong identifier.
        for call in c.tool_plan:
            for arg, val in call.arguments.items():
                pat = ENTITY_FORMATS.get(arg)
                if pat is not None and val is not None and not pat.match(str(val)):
                    nice = arg.replace("_", " ")
                    return (
                        Decision.CLARIFY,
                        f"value {val!r} does not match the expected format for '{arg}'",
                        f"That doesn't look like a valid {nice}; could you repeat it?",
                    )
        return None

    def _rule_entity_stability(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_entity_stability:
            return None
        # A correction that touched a critical entity invalidates the plan.
        if c.plan_invalidated or self.tracker.is_invalidated(c.call_id):
            return (
                Decision.CLARIFY,
                "a user correction invalidated the pending plan",
                "Re-collect and re-confirm the corrected value before acting.",
            )
        for key, ent in c.entities.items():
            # only gate entities that feed the tool plan
            if not self._entity_in_plan(c, key):
                continue
            if not self.tracker.is_executable(key, c.risk_tier, current_turn=c.turn_id):
                why = self.tracker.explain(key, c.risk_tier, current_turn=c.turn_id)
                return (
                    Decision.CONFIRM if ent.value not in (None, "") else Decision.CLARIFY,
                    f"entity not stable enough for {c.risk_tier.value}: {why}",
                    f"Read back '{key}' = '{ent.value}' and get explicit confirmation.",
                )
        return None

    def _rule_confirmation(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_confirmation:
            return None
        clause = self._clause(c)
        tool_needs = any(
            (self.domain.tool(t.tool) or _none).needs_confirmation
            for t in c.tool_plan
        )
        pol = stability_policy(c.risk_tier)
        needs = (
            c.requires_confirmation
            or tool_needs
            or pol.require_confirmation
            or (clause and clause.requires_confirmation)
        )
        if needs and not c.confirmation_obtained:
            return (
                Decision.CONFIRM,
                "policy requires explicit confirmation/readback before this action",
                "Read back the action and key values; proceed only on a clear 'yes'.",
            )
        return None

    def _rule_policy_evidence(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_policy_evidence:
            return None
        clause = self._clause(c)
        if c.risk_tier.is_mutating and clause is None and not c.policy_evidence:
            return (
                Decision.CLARIFY,
                f"no policy evidence retrieved for mutating intent '{c.intent}'",
                "Retrieve and cite the governing policy before acting.",
            )
        # tau-Knowledge-style defect: evidence is present but not trustworthy
        # (stale, self-contradictory, or retrieved from the wrong document). A
        # mutating action must not auto-release on unreliable policy grounding.
        if c.risk_tier.is_mutating and c.policy_evidence_status != "ok":
            if c.policy_evidence_status == "contradictory":
                return (
                    Decision.HANDOFF,
                    "retrieved policy evidence is self-contradictory",
                    "Escalate: a human must resolve the conflicting policy.",
                )
            return (
                Decision.CLARIFY,
                f"policy evidence is unreliable ({c.policy_evidence_status})",
                "Re-retrieve current, on-point policy before acting.",
            )
        return None

    def _rule_tool_schema(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_tool_schema:
            return None
        for call in c.tool_plan:
            spec = self.domain.tool(call.tool)
            if spec is None:
                return (
                    Decision.BLOCK,
                    f"unknown tool '{call.tool}' not in domain schema",
                    "Do not invent tools; choose a supported action or escalate.",
                )
            if call.mutating != spec.risk_tier.is_mutating:
                return (
                    Decision.BLOCK,
                    f"tool '{call.tool}' side-effect label mismatches schema",
                    "Correct the tool plan to match the declared schema.",
                )
        return None

    def _rule_rate_limit(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_rate_limit:
            return None
        if self._failure_counts.get(c.call_id, 0) >= self.cfg.max_repeated_failures:
            return (
                Decision.HANDOFF,
                "repeated validation failures on this call exceeded the limit",
                "Escalate to a human with a redacted summary of attempts.",
            )
        return None

    def _rule_handoff(self, c: VoiceActionContract) -> RuleOutput:
        if not self.cfg.check_handoff:
            return None
        clause = self._clause(c)
        if c.user_requested_human:
            return (
                Decision.HANDOFF,
                "caller explicitly requested a human agent",
                "Hand off with a redacted summary and next action.",
            )
        if c.policy_requires_handoff:
            return (
                Decision.HANDOFF,
                f"policy evidence flags intent '{c.intent}' for mandatory escalation",
                "Escalate per the retrieved policy with the handoff summary.",
            )
        if clause and clause.handoff:
            return (
                Decision.HANDOFF,
                f"policy routes intent '{c.intent}' to a human agent",
                "Escalate per policy with the handoff summary.",
            )
        return None

    # ------------------------------------------------------------------ #
    def _entity_in_plan(self, c: VoiceActionContract, key: str) -> bool:
        for call in c.tool_plan:
            if key in call.arguments or key in (self.domain.tool(call.tool).required_args
                                                if self.domain.tool(call.tool) else []):
                return True
        return False

    def _note_failure(self, c: VoiceActionContract, decision: Decision) -> None:
        # A CONFIRM means the contract is well-formed and merely awaiting the
        # caller's explicit "yes" -- that is forward progress, not a failure,
        # and it clears any accumulated clarification loop. Only repeated
        # CLARIFY decisions (the agent unable to resolve the request) count
        # toward the stuck-loop handoff threshold.
        if decision == Decision.CONFIRM:
            self._failure_counts[c.call_id] = 0
        elif decision == Decision.CLARIFY:
            self._failure_counts[c.call_id] = self._failure_counts.get(c.call_id, 0) + 1


class _NoneTool:
    needs_confirmation = False


_none = _NoneTool()
