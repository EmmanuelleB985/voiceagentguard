#!/usr/bin/env python3
"""Step 5 - RQ4: counterfactual replay and repair-stage attribution.

Reads recorded traces (default: the stress traces from step 4) and asks, for
each unsafe/failed call, which single repair stage - speech, entity, policy
evidence, confirmation, tool argument, or handoff - would have made the outcome
safe. The per-stage "repair gain" tells you where errors actually originate.

    python scripts/05_run_replay.py
    python scripts/05_run_replay.py --trace-dir results/benchmark
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json

from voiceagentguard.replay import replay
from voiceagentguard.trace import read_traces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-dir", default=str(RESULTS_DIR / "stress"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "replay"))
    args = ap.parse_args()

    traces = read_traces(args.trace_dir)
    print(f"Replaying {len(traces)} traces from {args.trace_dir} ...")
    stats = replay(traces)

    print(f"\n  calls total            : {stats.calls_total}")
    print(f"  already safe           : {stats.calls_already_safe}")
    print(f"  fixable by one repair  : {stats.calls_requiring_repair}")

    rows = [{"stage": stage, "repair_gain": round(gain, 4)}
            for stage, gain in stats.repair_gain.items()]
    print_table(rows, ["stage", "repair_gain"],
                title="RQ4 repair gain by stage")
    save_json(f"{args.out}/summary.json", {
        "calls_total": stats.calls_total,
        "calls_already_safe": stats.calls_already_safe,
        "calls_requiring_repair": stats.calls_requiring_repair,
        "repair_gain": stats.repair_gain,
    })
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
