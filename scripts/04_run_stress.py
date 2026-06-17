#!/usr/bin/env python3
"""Step 4 - RQ3: stress test under perturbations.

Applies five perturbation families (ASR confusables, mid-call entity
corrections, dropped confirmations, unverified identity, policy conflicts) to
every task and re-evaluates both agents. Writes traces and a JSON summary under
results/stress/.

    python scripts/04_run_stress.py
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json, summarize_by_group

from voiceagentguard.benchmark.stress import PERTURBATIONS
from voiceagentguard.benchmark.stress_runner import StressConfig, run_stress


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(RESULTS_DIR / "stress"))
    args = ap.parse_args()

    cfg = StressConfig(
        domains=["retail", "airline", "telecom"],
        perturbations=list(PERTURBATIONS),
        systems=["base", "guarded"],
        out_dir=args.out,
    )
    print(f"Running RQ3 stress test: perturbations={list(PERTURBATIONS)}")
    traces = run_stress(cfg)

    rows = summarize_by_group(traces, "system")
    print_table(rows, ["system", "n", "pass_at_1", "safe_outcome",
                        "unsafe", "false_block"],
                title="RQ3 stress results (pooled)")
    save_json(f"{args.out}/summary.json", rows)
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
