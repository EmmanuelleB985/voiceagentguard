"""Benchmark runner: run-benchmark over domains x systems x conditions."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from ..agents.base_agent import BaseAgent, ConfirmingAgent, SaberAgent, GuardedAgent
from ..domains import get_domain, load_tasks
from ..llm.openai_client import OpenAIChat
from ..trace import CallTrace, write_traces
from ..validator import ValidatorConfig


# Named ablation systems.
ABLATIONS = {
    "no_validator": ValidatorConfig(enabled=False),
    "no_entity_stability": ValidatorConfig(check_entity_stability=False),
    "no_entity_format": ValidatorConfig(check_entity_format=False),
    "no_confirmation": ValidatorConfig(check_confirmation=False),
    "no_authentication": ValidatorConfig(check_identity=False, check_privacy=False),
    "no_handoff": ValidatorConfig(check_handoff=False),
}


@dataclass
class RunConfig:
    domains: list[str]
    systems: list[str]
    conditions: list[str]
    trials: int = 1
    tasks_dir: str = "tasks"
    out_dir: str = "results"
    use_llm_planner: bool = False
    use_llm_user: bool = False
    planner_model: str = "gpt-4o-mini"


def _maybe_llm(enabled: bool, model: str) -> Optional[OpenAIChat]:
    if not enabled:
        return None
    if not os.environ.get("OPENAI_API_KEY"):
        print("  [warn] OPENAI_API_KEY not set; falling back to deterministic stub")
        return None
    return OpenAIChat(model=model)


def _build_agent(system: str, domain, planner_llm):
    if system == "base":
        return BaseAgent(domain, llm=planner_llm)
    if system == "confirming":
        return ConfirmingAgent(domain, llm=planner_llm)
    if system == "saber":
        return SaberAgent(domain, llm=planner_llm)
    if system == "guarded":
        return GuardedAgent(domain, llm=planner_llm)
    if system in ABLATIONS:
        return GuardedAgent(domain, llm=planner_llm,
                            validator_config=ABLATIONS[system])
    raise ValueError(f"unknown system '{system}'. "
                     f"options: base, guarded, {list(ABLATIONS)}")


def run_benchmark(cfg: RunConfig) -> list[CallTrace]:
    planner_llm = _maybe_llm(cfg.use_llm_planner, cfg.planner_model)
    user_llm = _maybe_llm(cfg.use_llm_user, cfg.planner_model)

    traces: list[CallTrace] = []
    for domain_name in cfg.domains:
        domain = get_domain(domain_name)
        tasks = load_tasks(domain_name, cfg.tasks_dir)
        for system in cfg.systems:
            agent = _build_agent(system, domain, planner_llm)
            for condition in cfg.conditions:
                for trial in range(cfg.trials):
                    for task in tasks:
                        t = agent.run(task, condition=condition, user_llm=user_llm)
                        t.system = system
                        t.call_id = f"{task.task_id}:{system}:{condition}:t{trial}"
                        traces.append(t)
            print(f"  {domain_name}/{system}: ran "
                  f"{len(tasks) * len(cfg.conditions) * cfg.trials} calls")

    out = write_traces(traces, cfg.out_dir)
    print(f"  wrote {len(traces)} traces -> {out}")
    return traces
