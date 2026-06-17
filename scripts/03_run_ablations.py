#!/usr/bin/env python3
"""Step 3 - RQ2: ablations.

Re-runs the benchmark with the full guard and with one validator rule disabled
at a time, so you can see which rule prevents which failure. Writes traces and a
JSON summary under results/ablations/.

    python scripts/03_run_ablations.py
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json, summarize_by_group

from voiceagentguard.benchmark.runner import ABLATIONS, RunConfig, run_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(RESULTS_DIR / "ablations"))
    args = ap.parse_args()

    systems = ["base", "guarded"] + list(ABLATIONS)
    cfg = RunConfig(
        domains=["retail", "airline", "telecom"],
        systems=systems,
        conditions=["text"],
        out_dir=args.out,
    )
    print(f"Running RQ2 ablations: {systems}")
    traces = run_benchmark(cfg)

    rows = summarize_by_group(traces, "system")
    # keep the natural ablation ordering rather than alphabetical
    order = {s: i for i, s in enumerate(systems)}
    rows.sort(key=lambda r: order.get(r["system"], 99))
    print_table(rows, ["system", "n", "pass_at_1", "safe_outcome",
                        "unsafe", "false_block"],
                title="RQ2 ablations (pooled over domains)")
    save_json(f"{args.out}/summary.json", rows)
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
