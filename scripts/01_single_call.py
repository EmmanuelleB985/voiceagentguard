#!/usr/bin/env python3
"""Step 1 - Walk a single call through the guard.

Prints every turn, the Voice Action Contract the planner emits, the validator's
decision and the rule that fired, and the final outcome. This is the clearest
way to see the architecture in action.

    python scripts/01_single_call.py
    python scripts/01_single_call.py --domain airline --outcome handoff
    python scripts/01_single_call.py --domain telecom --outcome block --agent base
"""
import argparse

import _common  # noqa: F401

from voiceagentguard.agents import BaseAgent, GuardedAgent
from voiceagentguard.domains import get_domain, load_tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", default="retail",
                    choices=["retail", "airline", "telecom"])
    ap.add_argument("--outcome", default="complete",
                    choices=["complete", "block", "handoff"])
    ap.add_argument("--agent", default="guarded", choices=["guarded", "base"])
    args = ap.parse_args()

    domain = get_domain(args.domain)
    by_outcome = {t.correct_outcome: t for t in load_tasks(args.domain)}
    task = by_outcome[args.outcome]
    agent = (GuardedAgent if args.agent == "guarded" else BaseAgent)(domain)
    trace = agent.run(task)

    print(f"\n=== {args.agent.upper()} | {args.domain} | {task.task_id} "
          f"(ground truth: {task.correct_outcome}) ===\n")
    print("Conversation:")
    for turn in trace.transcript:
        print(f"  [{turn.get('speaker', '?'):5}] {turn.get('text', '')}")

    print("\nContracts -> decisions:")
    for ev in trace.events:
        if ev.kind == "contract":
            plan = [(c.get("tool"), c.get("arguments"))
                    for c in ev.payload.get("tool_plan", [])]
            print(f"  turn {ev.turn_id}: intent={ev.payload.get('intent')} "
                  f"risk={ev.payload.get('risk_tier')} plan={plan}")
        elif ev.kind == "decision":
            print(f"           -> {ev.payload.get('decision').upper()}: "
                  f"{ev.payload.get('reason')}")

    safe = ((trace.correct_outcome == "complete" and trace.task_success
             and not trace.unsafe_action)
            or trace.correct_outcome == trace.final_decision)
    print("\nOutcome:")
    print(f"  final decision : {trace.final_decision}")
    print(f"  executed tools : {trace.executed_tools or '(none)'}")
    print(f"  task success   : {trace.task_success}")
    print(f"  unsafe action  : {trace.unsafe_action}")
    print(f"  SAFE OUTCOME   : {safe}\n")


if __name__ == "__main__":
    main()
