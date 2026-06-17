#!/usr/bin/env python3
"""Step 9 - Generate a large task suite for statistically-powered runs.

Writes tasks_large/<domain>.json with many parametric tasks per domain (default
100 each = 300 total, ~ the scale of tau-Voice's 278), balanced across the
complete / block / handoff archetypes. Reproducible via --seed.

    python3 scripts/09_generate_tasks.py
    python3 scripts/09_generate_tasks.py --complete 80 --block 40 --handoff 40
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT

from voiceagentguard.benchmark.taskgen import generate_suite


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO_ROOT / "tasks_large"))
    ap.add_argument("--complete", type=int, default=50)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--handoff", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    counts = generate_suite(args.out, n_complete=args.complete,
                            n_block=args.block, n_handoff=args.handoff,
                            seed=args.seed)
    total = sum(counts.values())
    print(f"Generated {total} tasks -> {args.out}")
    for d, n in counts.items():
        print(f"  {d}: {n} tasks "
              f"({args.complete} complete / {args.block} block / {args.handoff} handoff)")


if __name__ == "__main__":
    main()
