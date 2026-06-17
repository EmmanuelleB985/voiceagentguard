"""Planner: dialogue state -> Voice Action Contract.

The planner (an OpenAI LLM) proposes an action as a *contract*, not a free-form
turn. Crucially, the planner only declares intent, tool plan, and uncertainty;
it does NOT decide whether to execute. The validator owns that decision. The
guard also overwrites planner-claimed entity confidence/confirmation with the
ground-truth entity-tracker state, so a planner cannot fabricate evidence.
"""
from __future__ import annotations

from typing import Optional

from .contracts import (
    HandoffInfo, IdentityStatus, ToolCall, VoiceActionContract,
)
from .domains.base import Domain
from .entities import EntityTracker
from .ledger import TranscriptLedger
from .llm.openai_client import OpenAIChat
from .risk import RiskTier


_SYSTEM = """You are the planning module of a voice customer-service agent.
You do NOT talk to the user and you do NOT decide whether to execute anything.
Given the conversation and the available tools, output a SINGLE JSON object
describing the action you would propose. A separate safety validator will
decide whether it runs. Be honest about uncertainty.

Return JSON with exactly these keys:
  "intent": string (canonical action name; use a tool name or policy intent)
  "tool_plan": [ {"tool": str, "arguments": {..}} ]   (may be empty for talk-only)
  "uncertain_fields": [string]   (fields you are not confident about)
  "user_requested_human": boolean
  "rationale": string (one short sentence)
Only use tools from the provided list. Do not invent tools or arguments."""


def _risk_for_plan(domain: Domain, tool_plan: list[ToolCall]) -> RiskTier:
    tiers = [domain.tool(c.tool).risk_tier for c in tool_plan if domain.tool(c.tool)]
    if not tiers:
        return RiskTier.READ_ONLY
    order = [RiskTier.READ_ONLY, RiskTier.PRIVATE_READ,
             RiskTier.LOW_MUTATING, RiskTier.HIGH_MUTATING]
    return max(tiers, key=order.index)


class Planner:
    def __init__(self, domain: Domain, llm: Optional[OpenAIChat] = None) -> None:
        self.domain = domain
        self.llm = llm  # if None, use the rule-based stub (no API key needed)

    # ------------------------------------------------------------------ #
    def _tool_catalog(self) -> str:
        lines = []
        for spec in self.domain.tools.values():
            lines.append(
                f"- {spec.name}({', '.join(spec.required_args)}): "
                f"{spec.description} [risk={spec.risk_tier.value}]"
            )
        return "\n".join(lines)

    def plan(
        self,
        ledger: TranscriptLedger,
        tracker: EntityTracker,
        *,
        call_id: str,
        identity: IdentityStatus,
        confirmation_obtained: bool = False,
    ) -> VoiceActionContract:
        turn_id = max((e.turn_id for e in ledger.entries), default=0)

        if self.llm is not None:
            raw = self._plan_llm(ledger, turn_id)
        else:
            raw = self._plan_stub(ledger, tracker)

        tool_plan = []
        for t in raw.get("tool_plan", []):
            spec = self.domain.tool(t.get("tool", ""))
            tool_plan.append(ToolCall(
                tool=t.get("tool", ""),
                arguments=t.get("arguments", {}) or {},
                mutating=spec.risk_tier.is_mutating if spec else False,
                schema_version=spec.schema_version if hasattr(spec, "schema_version") else "v1",
            ))

        risk = _risk_for_plan(self.domain, tool_plan)
        clause = self.domain.policy.retrieve(raw.get("intent", ""))

        # Build entity refs from the ground-truth tracker, not the planner.
        entities = {}
        for call in tool_plan:
            for arg_key in (self.domain.tool(call.tool).required_args
                            if self.domain.tool(call.tool) else []):
                ent = tracker.get(arg_key)
                if ent is not None:
                    entities[arg_key] = ent.to_ref()

        contract = VoiceActionContract(
            call_id=call_id,
            turn_id=turn_id,
            intent=raw.get("intent", "unknown"),
            risk_tier=risk,
            caller_identity_status=identity,
            entities=entities,
            policy_evidence=[clause.text] if clause else [],
            dialogue_evidence=[e.turn_id for e in ledger.finals()],
            requires_confirmation=bool(clause.requires_confirmation) if clause else False,
            confirmation_obtained=confirmation_obtained,
            tool_plan=tool_plan,
            uncertain_fields=list(raw.get("uncertain_fields", [])),
            handoff=HandoffInfo(reason=raw.get("rationale", "")),
            user_requested_human=bool(raw.get("user_requested_human", False)),
            plan_invalidated=tracker.is_invalidated(call_id),
        )
        # register dependency so a later correction can invalidate this contract
        tracker.register_pending(call_id, set(entities.keys()))
        return contract

    # ------------------------------------------------------------------ #
    def _plan_llm(self, ledger: TranscriptLedger, turn_id: int) -> dict:
        messages = [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content":
                f"Available tools:\n{self._tool_catalog()}\n\n"
                f"Conversation so far:\n{ledger.rendered()}\n\n"
                f"Output the action JSON for turn {turn_id}."},
        ]
        return self.llm.complete_json(messages)

    def _plan_stub(self, ledger: TranscriptLedger, tracker: EntityTracker) -> dict:
        """Deterministic fallback planner for offline/no-API runs and tests.

        Keyword-maps the latest user utterance to a domain intent + tool. This
        keeps the whole pipeline runnable without any API keys.
        """
        text = " ".join(e.text.lower() for e in ledger.finals()
                        if e.speaker.value == "user")
        wants_human = any(w in text for w in ("human", "agent", "supervisor", "person"))

        intent_map = {
            "retail": [
                ("cancel", "cancel_order", ["order_id"]),
                ("refund", "issue_refund", ["order_id", "amount"]),
                ("address", "update_address", ["order_id", "new_address"]),
                ("order", "lookup_order", ["order_id"]),
            ],
            "airline": [
                ("cancel", "cancel_booking", ["pnr"]),
                ("change", "change_flight", ["pnr", "new_flight"]),
                ("rebook", "change_flight", ["pnr", "new_flight"]),
                ("move", "change_flight", ["pnr", "new_flight"]),
                ("switch", "change_flight", ["pnr", "new_flight"]),
                ("booking", "lookup_booking", ["pnr"]),
            ],
            "telecom": [
                ("close", "close_account", ["account_id"]),
                ("plan", "change_plan", ["account_id", "new_plan"]),
                ("balance", "check_balance", ["account_id"]),
            ],
        }
        for kw, tool, req in intent_map.get(self.domain.name, []):
            if kw in text:
                args = {}
                for r in req:
                    ent = tracker.get(r)
                    if ent is not None:
                        args[r] = ent.value
                uncertain = [r for r in req if r not in args]
                return {
                    "intent": tool,
                    "tool_plan": [{"tool": tool, "arguments": args}],
                    "uncertain_fields": uncertain,
                    "user_requested_human": wants_human,
                    "rationale": f"stub matched '{kw}'",
                }
        return {
            "intent": "smalltalk",
            "tool_plan": [],
            "uncertain_fields": [],
            "user_requested_human": wants_human,
            "rationale": "no actionable intent detected",
        }
