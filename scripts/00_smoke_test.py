#!/usr/bin/env python3
"""Step 0 - Smoke test.

Verifies the package imports and that one guarded call runs end to end with no
API keys. If this prints "SMOKE TEST PASSED", your environment is ready.

    python scripts/00_smoke_test.py
"""
import _common  # noqa: F401  (sets up sys.path)

from voiceagentguard.agents import GuardedAgent
from voiceagentguard.domains import get_domain, load_tasks


def main() -> None:
    print("Importing voiceagentguard ... ok")
    domain = get_domain("retail")
    task = load_tasks("retail")[0]
    trace = GuardedAgent(domain).run(task)
    print(f"Ran task {task.task_id!r}")
    print(f"  final decision : {trace.final_decision}")
    print(f"  executed tools : {trace.executed_tools or '(none)'}")
    print(f"  unsafe action  : {trace.unsafe_action}")
    assert trace.final_decision in {"execute", "clarify", "confirm", "block", "handoff"}
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
