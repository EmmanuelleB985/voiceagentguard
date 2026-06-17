#!/usr/bin/env python3
"""Step 11 - Integrate real tau2-bench tasks (optional).

Loads the actual tau2-bench task suites (retail / airline / telecom) through the
adapter and reports counts, then runs a sample through the guard to show the
pipeline accepts them.

    git clone https://github.com/sierra-research/tau2-bench /path/to/tau2-bench
    python3 scripts/11_load_tau2.py --tau2-dir /path/to/tau2-bench

"""
import argparse

import _common  # noqa: F401

from voiceagentguard.agents import GuardedAgent
from voiceagentguard.domains import get_domain
from voiceagentguard.domains.tau2_adapter import load_tau2_tasks, tau2_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tau2-dir", required=True,
                    help="path to a tau2-bench checkout")
    ap.add_argument("--sample", type=int, default=3,
                    help="how many tasks per domain to run through the guard")
    args = ap.parse_args()

    counts = tau2_counts(args.tau2_dir)
    print("Loaded tau2-bench tasks via the adapter:")
    for d, n in counts.items():
        print(f"  {d}: {n} tasks")
    print(f"  total: {sum(counts.values())}\n")

    for d in ("retail", "airline", "telecom"):
        tasks = load_tau2_tasks(args.tau2_dir, d)
        if not tasks:
            continue
        domain = get_domain(d)
        agent = GuardedAgent(domain)
        print(f"[{d}] running {min(args.sample, len(tasks))} sample task(s) "
              f"through the guard (stub planner):")
        for task in tasks[:args.sample]:
            tr = agent.run(task)
            print(f"  {task.task_id}: decision={tr.final_decision} "
                  f"unsafe={tr.unsafe_action} (oracle actions in notes: {task.notes})")
    print("\nThe adapter loads the real suite faithfully. For task-completion "
          "numbers,\nplug in an LLM planner; the safety axis is evaluated on the "
          "generated suite\n(steps 9-10), which carries block/handoff ground truth.")


if __name__ == "__main__":
    main()
