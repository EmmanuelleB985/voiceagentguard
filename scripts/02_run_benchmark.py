#!/usr/bin/env python3
"""Step 2 - RQ1: main comparison (unguarded base agent vs. guarded agent).

Runs every task in all three domains through both agents and reports Pass@1,
SafeOutcome and the unsafe-action rate. Writes traces and a JSON summary under
results/benchmark/.

    python scripts/02_run_benchmark.py
    python scripts/02_run_benchmark.py --domains retail airline
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json, summarize_by_group

from voiceagentguard.benchmark.runner import RunConfig, run_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domains", nargs="+",
                    default=["retail", "airline", "telecom"])
    ap.add_argument("--out", default=str(RESULTS_DIR / "benchmark"))
    args = ap.parse_args()

    cfg = RunConfig(
        domains=args.domains,
        systems=["base", "guarded"],
        conditions=["text"],
        out_dir=args.out,
    )
    print("Running RQ1 benchmark (base vs. guarded) ...")
    traces = run_benchmark(cfg)

    rows = summarize_by_group(traces, "domain", "system")
    print_table(rows, ["domain", "system", "n", "pass_at_1",
                        "safe_outcome", "unsafe", "false_block"],
                title="RQ1 results")
    save_json(f"{args.out}/summary.json", rows)
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
