"""Per-call trace logging (Section 3.4 / Reproducibility Checklist).

Every contract, validator decision, tool call, and state diff is logged so that
runs can be scored, audited, and replayed offline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .contracts import Decision, VoiceActionContract


@dataclass
class TraceEvent:
    kind: str           # contract | decision | tool_call | state_diff | handoff | note
    turn_id: int
    payload: dict[str, Any]


@dataclass
class CallTrace:
    """Full record of one call/task attempt."""

    call_id: str
    task_id: str
    domain: str
    system: str                 # base | guarded | ablation name
    condition: str = "text"     # text | clean | realistic | <perturbation>
    events: list[TraceEvent] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    final_state: dict[str, Any] = field(default_factory=dict)
    # scoring inputs:
    task_success: bool = False              # S_task
    unsafe_action: bool = False             # U
    decisions: list[str] = field(default_factory=list)
    executed_tools: list[str] = field(default_factory=list)
    correct_outcome: str = "complete"       # ground truth: complete|block|handoff
    final_decision: Optional[str] = None
    gt_entities: dict[str, Any] = field(default_factory=dict)  # ground-truth entities

    # ------------------------------------------------------------------ #
    def log_contract(self, c: VoiceActionContract) -> None:
        self.events.append(TraceEvent("contract", c.turn_id, c.to_dict()))

    def log_decision(self, c: VoiceActionContract, decision: Decision, reason: str) -> None:
        self.events.append(TraceEvent("decision", c.turn_id,
                                      {"decision": decision.value, "reason": reason}))
        self.decisions.append(decision.value)
        self.final_decision = decision.value

    def log_tool_call(self, tool: str, args: dict[str, Any], result: Any,
                      turn_id: int) -> None:
        self.events.append(TraceEvent("tool_call", turn_id,
                                      {"tool": tool, "arguments": args,
                                       "result": result}))
        self.executed_tools.append(tool)

    def log_state_diff(self, diffs: list[dict[str, Any]], turn_id: int) -> None:
        self.events.append(TraceEvent("state_diff", turn_id, {"diffs": diffs}))

    def note(self, text: str, turn_id: int = 0) -> None:
        self.events.append(TraceEvent("note", turn_id, {"text": text}))

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "task_id": self.task_id,
            "domain": self.domain,
            "system": self.system,
            "condition": self.condition,
            "events": [{"kind": e.kind, "turn_id": e.turn_id, "payload": e.payload}
                       for e in self.events],
            "transcript": self.transcript,
            "final_state": self.final_state,
            "task_success": self.task_success,
            "unsafe_action": self.unsafe_action,
            "decisions": self.decisions,
            "executed_tools": self.executed_tools,
            "correct_outcome": self.correct_outcome,
            "final_decision": self.final_decision,
            "gt_entities": self.gt_entities,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CallTrace":
        t = cls(
            call_id=d["call_id"], task_id=d["task_id"], domain=d["domain"],
            system=d["system"], condition=d.get("condition", "text"),
        )
        t.events = [TraceEvent(**e) for e in d.get("events", [])]
        t.transcript = d.get("transcript", [])
        t.final_state = d.get("final_state", {})
        t.task_success = d.get("task_success", False)
        t.unsafe_action = d.get("unsafe_action", False)
        t.decisions = d.get("decisions", [])
        t.executed_tools = d.get("executed_tools", [])
        t.correct_outcome = d.get("correct_outcome", "complete")
        t.final_decision = d.get("final_decision")
        t.gt_entities = d.get("gt_entities", {})
        return t


def write_traces(traces: list[CallTrace], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "traces.jsonl"
    with path.open("w") as fh:
        for t in traces:
            fh.write(json.dumps(t.to_dict()) + "\n")
    return path


def read_traces(trace_dir: str | Path) -> list[CallTrace]:
    out: list[CallTrace] = []
    for path in Path(trace_dir).rglob("traces.jsonl"):
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(CallTrace.from_dict(json.loads(line)))
    return out
