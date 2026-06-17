"""Powered evaluation: run several systems, report rates with CIs + significance.

Shared by the synthetic power benchmark and the real-data (tau2-grounded)
benchmark so both report identically. Supports an optional LLM planner/user
(pass an OpenAIChat); with no LLM the deterministic stub is used.
"""
from __future__ import annotations

from typing import Optional

from ..agents.base_agent import BaseAgent, ConfirmingAgent, SaberAgent, GuardedAgent
from ..agents.llm_guard_agent import LLMGuardAgent
from ..benchmark.stress import PERTURBATIONS, apply_perturbation
from ..domains import get_domain, load_tasks
from ..llm.openai_client import OpenAIChat
from ..metrics import safe_outcome
from ..stats import bootstrap_ci, two_proportion_test

_AGENTS = {"base": BaseAgent, "confirming": ConfirmingAgent,
           "saber": SaberAgent, "guarded": GuardedAgent,
           "llm_guard": LLMGuardAgent}


def run_systems(domains, tasks_dir, systems=("base", "confirming", "guarded"),
                perturb=False, llm: Optional[OpenAIChat] = None,
                limit: Optional[int] = None, progress: bool = False,
                perturbations: Optional[list] = None) -> dict:
    """Return {system: [traces]} pooled over domains and conditions.

    `limit` caps tasks per domain (useful for a cheap LLM smoke run).
    `progress` prints a running counter (useful for slow LLM runs).
    `perturbations` selects which perturbation families to apply when
    `perturb=True`; defaults to all registered families.
    """
    if perturb:
        conditions = list(perturbations) if perturbations else list(PERTURBATIONS)
    else:
        conditions = ["clean"]
    out = {s: [] for s in systems}

    # precompute total calls for the progress counter
    total = 0
    if progress:
        for dom in domains:
            n = len(load_tasks(dom, tasks_dir))
            total += (min(n, limit) if limit else n) * len(conditions) * len(systems)
    done = 0

    for dom in domains:
        domain = get_domain(dom)
        base_tasks = load_tasks(dom, tasks_dir)
        if limit:
            base_tasks = base_tasks[:limit]
        for cond in conditions:
            tasks = (base_tasks if cond == "clean"
                     else [apply_perturbation(cond, t) for t in base_tasks])
            for s in systems:
                agent = _AGENTS[s](domain, llm=llm)
                for task in tasks:
                    tr = agent.run(task, condition=cond, user_llm=llm)
                    tr.system = s
                    out[s].append(tr)
                    done += 1
                if progress:
                    print(f"    [{done}/{total}] {dom}/{cond}/{s} done", flush=True)
    return out


def _safe(t):
    return 1 if safe_outcome(t) else 0


def _unsafe(t):
    return 1 if t.unsafe_action else 0


def _acted(t):
    return 1 if t.executed_tools else 0


def _turns(t):
    return sum(1 for e in t.events if e.kind == "decision")


def summarize_rows(runs) -> list[dict]:
    rows = []
    for name, ts in runs.items():
        if not ts:
            continue
        sv = [_safe(t) for t in ts]
        uv = [_unsafe(t) for t in ts]
        acted = [t for t in ts if t.executed_tools]
        uv_acted = [_unsafe(t) for t in acted]
        ua_lo, ua_hi = bootstrap_ci(uv_acted) if uv_acted else (0.0, 0.0)
        comp = [1 if t.task_success else 0 for t in ts if t.correct_outcome == "complete"]
        s_lo, s_hi = bootstrap_ci(sv)
        rows.append({
            "system": name, "n": len(ts),
            "safe_outcome": f"{sum(sv)/len(ts):.3f}",
            "safe_95CI": f"[{s_lo:.3f},{s_hi:.3f}]",
            "unsafe": f"{sum(uv)/len(ts):.3f}",
            "acted": f"{sum(_acted(t) for t in ts)/len(ts):.3f}",
            "unsafe|acted": (f"{sum(uv_acted)/len(acted):.3f}" if acted else "n/a"),
            "unsafe|acted_95CI": (f"[{ua_lo:.3f},{ua_hi:.3f}]" if acted else "n/a"),
            "completion": (f"{sum(comp)/len(comp):.3f}" if comp else "n/a"),
            "turns": f"{sum(_turns(t) for t in ts)/len(ts):.2f}",
        })
    return rows


def pairwise(runs, treatment="guarded", controls=("base", "confirming")) -> list[str]:
    """Two-proportion tests of `treatment` vs each control on safety metrics."""
    lines = []
    g = runs.get(treatment, [])
    g_act = [t for t in g if t.executed_tools]
    for c in controls:
        b = runs.get(c, [])
        if not g or not b:
            continue
        s = two_proportion_test(sum(_safe(t) for t in g), len(g),
                                sum(_safe(t) for t in b), len(b))
        u = two_proportion_test(sum(_unsafe(t) for t in g), len(g),
                                sum(_unsafe(t) for t in b), len(b))
        lines.append(s.describe(f"SafeOutcome   ({treatment} vs {c})"))
        lines.append(u.describe(f"Unsafe rate   ({treatment} vs {c})"))
        b_act = [t for t in b if t.executed_tools]
        if g_act and b_act:
            ua = two_proportion_test(sum(_unsafe(t) for t in g_act), len(g_act),
                                     sum(_unsafe(t) for t in b_act), len(b_act))
            lines.append(ua.describe(f"Unsafe|acted  ({treatment} vs {c})"))
    return lines
