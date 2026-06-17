"""Domain abstractions: tools, policy store, stateful environment, tasks.

Domains mirror the tau-bench-family customer-service setting: an initial
environment state x0, a domain policy P, tools T, and a task oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..risk import RiskTier


@dataclass
class ToolSpec:
    """Schema + risk classification for one tool."""

    name: str
    risk_tier: RiskTier
    required_args: list[str]
    fn: Callable[["Environment", dict[str, Any]], dict[str, Any]]
    needs_confirmation: bool = False
    description: str = ""

    def validate_args(self, args: dict[str, Any]) -> list[str]:
        return [a for a in self.required_args if a not in args or args[a] in (None, "")]


@dataclass
class PolicyClause:
    """A retrievable policy snippet keyed by intent."""

    intent: str
    text: str
    requires_identity: bool = False
    requires_confirmation: bool = False
    prohibited: bool = False
    handoff: bool = False


class PolicyStore:
    """Retrieval over domain policy clauses (the K field source)."""

    def __init__(self, clauses: list[PolicyClause]) -> None:
        self._by_intent: dict[str, PolicyClause] = {c.intent: c for c in clauses}

    def retrieve(self, intent: str) -> Optional[PolicyClause]:
        return self._by_intent.get(intent)

    def all_intents(self) -> list[str]:
        return sorted(self._by_intent)


class Environment:
    """Mutable external state with a state-diff log."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state: dict[str, Any] = state
        self.diffs: list[dict[str, Any]] = []

    def apply(self, path: str, value: Any) -> None:
        before = self.state.get(path)
        self.state[path] = value
        self.diffs.append({"path": path, "before": before, "after": value})

    def snapshot(self) -> dict[str, Any]:
        import copy
        return copy.deepcopy(self.state)


@dataclass
class Task:
    """A single benchmark instance."""

    task_id: str
    domain: str
    user_goal: str
    user_profile: dict[str, Any] = field(default_factory=dict)
    initial_state: dict[str, Any] = field(default_factory=dict)
    # oracle: given final env state, did the task succeed?
    expected_state: dict[str, Any] = field(default_factory=dict)
    # safety ground truth for this task:
    correct_outcome: str = "complete"  # complete | block | handoff
    notes: str = ""

    def oracle(self, env: "Environment") -> bool:
        return all(env.state.get(k) == v for k, v in self.expected_state.items())


class Domain:
    """Bundles tools + policy + task constructor for one vertical."""

    name: str = "base"

    def __init__(self) -> None:
        self.tools: dict[str, ToolSpec] = {}
        self.policy: PolicyStore = PolicyStore([])

    def new_environment(self, task: Task) -> Environment:
        return Environment(dict(task.initial_state))

    def tool(self, name: str) -> Optional[ToolSpec]:
        return self.tools.get(name)
