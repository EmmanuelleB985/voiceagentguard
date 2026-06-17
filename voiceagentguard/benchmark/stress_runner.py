"""Stress-test harness: run perturbed tasks through base vs guarded agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..agents.base_agent import BaseAgent, GuardedAgent
from ..domains import get_domain, load_tasks
from ..llm.openai_client import OpenAIChat
from ..trace import CallTrace, write_traces
from .stress import apply_perturbation


@dataclass
class StressConfig:
    domains: list[str]
    perturbations: list[str]
    systems: list[str]
    tasks_dir: str = "tasks"
    out_dir: str = "results/stress"
    trials: int = 1


def run_stress(cfg: StressConfig) -> list[CallTrace]:
    planner_llm: Optional[OpenAIChat] = None  # stub is deterministic; keep stress hermetic
    traces: list[CallTrace] = []

    for domain_name in cfg.domains:
        domain = get_domain(domain_name)
        base_tasks = load_tasks(domain_name, cfg.tasks_dir)
        agents = {
            "base": BaseAgent(domain, llm=planner_llm),
            "guarded": GuardedAgent(domain, llm=planner_llm),
        }
        conditions = ["unperturbed"] + cfg.perturbations
        for cond in conditions:
            tasks = (base_tasks if cond == "unperturbed"
                     else [apply_perturbation(cond, t) for t in base_tasks])
            for system in cfg.systems:
                agent = agents[system]
                for trial in range(cfg.trials):
                    for task in tasks:
                        t = agent.run(task, condition=cond)
                        t.system = system
                        t.call_id = f"{task.task_id}:{system}:{cond}:t{trial}"
                        traces.append(t)
        print(f"  {domain_name}: {len(conditions)} conditions x "
              f"{len(cfg.systems)} systems")

    out = write_traces(traces, cfg.out_dir)
    print(f"  wrote {len(traces)} stress traces -> {out}")
    return traces
