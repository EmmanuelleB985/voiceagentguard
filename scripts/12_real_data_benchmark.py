#!/usr/bin/env python3
"""Step 12 - Real-data benchmark (tau2-bench-grounded, 3 systems).

Builds a safety-evaluation suite whose caller identities and primary identifiers
are REAL tau2-bench values (not synthetic), then runs base / confirming / guarded
with 95% CIs and pairwise significance tests. This is the non-synthetic
counterpart to step 10.

    git clone https://github.com/sierra-research/tau2-bench /path/to/tau2-bench
    python3 scripts/12_real_data_benchmark.py --tau2-dir /path/to/tau2-bench

Telecom's tau2 dump reuses a single customer id across all variants, so by
default only retail and airline (which expose diverse real identifiers) are
grounded; pass --domains to override.
"""
import argparse
import os

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT, print_table, save_json

from voiceagentguard.benchmark.power import run_systems, summarize_rows, pairwise
from voiceagentguard.benchmark.taskgen_grounded import generate_grounded_suite
from voiceagentguard.llm.openai_client import OpenAIChat

COLS = ["system", "n", "safe_outcome", "unsafe", "acted",
        "unsafe|acted", "completion", "turns"]

CANONICAL_PERTURBATIONS = [
    "asr_confusable", "entity_correction", "missing_confirmation",
    "unverified_identity", "policy_conflict",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tau2-dir", required=True, help="path to a tau2-bench checkout")
    ap.add_argument("--domains", nargs="+", default=["retail", "airline"])
    ap.add_argument("--systems", nargs="+",
                    default=["base", "confirming", "saber", "llm_guard", "guarded"],
                    help="which systems to run")
    ap.add_argument("--perturbations", nargs="+", default=CANONICAL_PERTURBATIONS,
                    help="which perturbation families to apply")
    ap.add_argument("--out-tasks", default=str(REPO_ROOT / "tasks_real"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "real"))
    ap.add_argument("--llm-planner", action="store_true",
                    help="use the OpenAI planner instead of the stub (needs OPENAI_API_KEY)")
    ap.add_argument("--model", default="gpt-4o-mini",
                    help="planner model when --llm-planner is set")
    args = ap.parse_args()

    llm = None
    if args.llm_planner:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("--llm-planner needs OPENAI_API_KEY")
        llm = OpenAIChat(model=args.model)

    counts = generate_grounded_suite(args.tau2_dir, args.out_tasks,
                                     domains=tuple(args.domains))
    total = sum(counts.values())
    print(f"Grounded {total} tasks from real tau2-bench data: {counts} "
          f"(planner={'OpenAI:' + args.model if llm else 'stub'})")
    print("(caller identity + primary id are real tau2 values; "
          "secondary slots and safety labels are assigned)\n")

    print("Clean condition ...")
    clean = run_systems(args.domains, args.out_tasks, systems=args.systems,
                        perturb=False, llm=llm)
    print_table(summarize_rows(clean), COLS, title="Real-data, clean")
    controls = [c for c in ("base", "confirming", "saber", "llm_guard")
                if c in args.systems]
    for line in pairwise(clean, controls=controls):
        print("  " + line)

    print(f"\nPerturbed conditions ({len(args.perturbations)} families) ...")
    stress = run_systems(args.domains, args.out_tasks, systems=args.systems,
                         perturb=True, perturbations=args.perturbations, llm=llm)
    print_table(summarize_rows(stress), COLS, title="Real-data, under perturbation")
    for line in pairwise(stress, controls=controls):
        print("  " + line)

    save_json(f"{args.out}/summary.json",
              {"counts": counts, "clean": summarize_rows(clean),
               "stress": summarize_rows(stress)})
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
