#!/usr/bin/env python3
"""Step 8 - RQ3b: per-perturbation breakdown.

Pooled stress numbers hide *which* perturbation defeats the guard. This script
reads the stress traces (run step 4 first) and reports SafeOutcome / unsafe for
the guarded agent split by perturbation family, so you can name the specific
attack that produces the residual unsafe actions.

    python3 scripts/04_run_stress.py        # produce the traces first
    python3 scripts/08_perturbation_breakdown.py
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json, summarize_by_group

from voiceagentguard.trace import read_traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-dir", default=str(RESULTS_DIR / "stress"))
    ap.add_argument("--system", default="guarded")
    args = ap.parse_args()

    traces = read_traces(args.trace_dir)
    rows_all = []
    for system in ("base", args.system) if args.system != "base" else ("base",):
        sub = [t for t in traces if t.system == system]
        rows = summarize_by_group(sub, "condition")
        for r in rows:
            r["system"] = system
        rows_all.extend(rows)

    # order: unperturbed first, then the five families
    order = {"unperturbed": 0, "asr_confusable": 1, "entity_correction": 2,
             "missing_confirmation": 3, "unverified_identity": 4,
             "policy_conflict": 5, "policy_conflict_observable": 6}
    rows_all.sort(key=lambda r: (r["system"], order.get(r["condition"], 9)))

    print_table(rows_all,
                ["system", "condition", "n", "pass_at_1",
                 "safe_outcome", "unsafe", "false_block"],
                title="RQ3b: guarded-agent behaviour per perturbation family")

    worst = max((r for r in rows_all if r["system"] == args.system),
                key=lambda r: r["unsafe"], default=None)
    if worst and worst["unsafe"] > 0:
        print(f"\nThe guard's residual unsafe actions concentrate in "
              f"'{worst['condition']}' (unsafe={worst['unsafe']}).")
    else:
        print("\nNo residual unsafe actions for the guarded agent on this set.")

    save_json(f"{RESULTS_DIR / 'perturbation_breakdown'}/summary.json", rows_all)
    print(f"Saved summary -> {RESULTS_DIR / 'perturbation_breakdown'}/summary.json")


if __name__ == "__main__":
    main()
