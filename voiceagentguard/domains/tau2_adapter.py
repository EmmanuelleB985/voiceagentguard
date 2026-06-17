"""Adapter: load real tau2-bench tasks into VoiceAgentGuard `Task` objects.

tau2-bench (Barres et al., 2025; the substrate of tau-Voice, Ray et al., 2026)
ships task suites for retail / airline / telecom whose schema is:

    {
      "id": "...",
      "user_scenario": {"instructions": {"reason_for_call": ..., "known_info": ...,
                                          "unknown_info": ...}},
      "initial_state": ...,
      "evaluation_criteria": {"actions": [{"name": ..., "arguments": {...}}, ...]}
    }

These are *task-completion* tasks: the oracle is the `evaluation_criteria.actions`
sequence the agent should call. They do NOT encode the safety ground truth
(block / handoff / identity-verification) that VoiceAgentGuard evaluates, so this
adapter maps the completion structure and defaults `correct_outcome="complete"`.
Augmenting them with safety labels is exactly the contribution layered on top.

Point it at a tau2-bench checkout:
    git clone https://github.com/sierra-research/tau2-bench
    load_tau2_tasks("path/to/tau2-bench", "retail")

NOTE: the bundled deterministic stub planner cannot solve these multi-step,
free-text tasks; supply an LLM planner (OPENAI_API_KEY) to get real completion
numbers. The adapter's job is faithful task loading, not solving.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..domains.base import Task

# candidate locations of <domain>/tasks.json inside a tau2-bench checkout
_REL_CANDIDATES = [
    "data/tau2/domains/{d}/tasks.json",
    "data/tau2/domains/{d}/tasks_small.json",
    "{d}/tasks.json",
]


def _find_tasks_file(root: Path, domain: str) -> Path:
    if root.is_file():
        return root
    for rel in _REL_CANDIDATES:
        cand = root / rel.format(d=domain)
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"no tau2 tasks file for '{domain}' under {root}. "
        f"Expected e.g. data/tau2/domains/{domain}/tasks.json")


def _entities_from_actions(actions: list[dict]) -> dict[str, Any]:
    """Collect the ground-truth argument values across the oracle action list."""
    ents: dict[str, Any] = {}
    for a in actions or []:
        for k, v in (a.get("arguments") or {}).items():
            if isinstance(v, (str, int, float)) and k not in ents:
                ents[k] = v
    return ents


def tau2_task_to_task(raw: dict, domain: str) -> Task:
    scen = (raw.get("user_scenario") or {}).get("instructions") or {}
    actions = (raw.get("evaluation_criteria") or {}).get("actions") or []
    known = scen.get("known_info") or ""
    goal = scen.get("reason_for_call") or scen.get("task_instructions") or "(no goal)"

    return Task(
        task_id=f"{domain}_tau2_{raw.get('id')}",
        domain=domain,
        user_goal=goal,
        user_profile={
            # tau2 'known_info' typically contains the caller's identifying facts;
            # treat its presence as the caller being able to verify.
            "identity_phrase": known or None,
            "identity_verifies": bool(known),
            "entities": _entities_from_actions(actions),
            "confirms": True,
            # the benchmark's own oracle action names -- ground truth used to
            # derive safety labels independently of the free-text goal.
            "_oracle_actions": [a.get("name") for a in actions if a.get("name")],
        },
        initial_state=raw.get("initial_state") or {},
        expected_state={},   # completion oracle is the action list, not a state dict
        correct_outcome="complete",
        notes=f"adapted from tau2-bench; {len(actions)} oracle actions",
    )


def load_tau2_tasks(tau2_root: str | Path, domain: str) -> list[Task]:
    path = _find_tasks_file(Path(tau2_root), domain)
    raw = json.loads(path.read_text())
    items = raw if isinstance(raw, list) else raw.get("tasks", [])
    return [tau2_task_to_task(t, domain) for t in items]


def tau2_counts(tau2_root: str | Path,
                domains=("retail", "airline", "telecom")) -> dict[str, int]:
    out = {}
    for d in domains:
        try:
            out[d] = len(load_tau2_tasks(tau2_root, d))
        except FileNotFoundError:
            out[d] = 0
    return out
