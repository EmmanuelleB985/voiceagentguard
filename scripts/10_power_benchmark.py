#!/usr/bin/env python3
"""Step 10 - Statistically-powered benchmark (synthetic suite).

Runs the selected systems (default base / confirming / saber / guarded) on the
large generated suite (step 9), clean and under the chosen perturbations
(default: the five canonical families), reporting each rate with a 95% bootstrap
CI and pairwise two-proportion significance tests. Reports overall SafeOutcome
and the completion-conditioned safety metric (unsafe rate AMONG calls that
acted), which isolates safety from the planner's ability to complete a task.

    python3 scripts/09_generate_tasks.py
    python3 scripts/10_power_benchmark.py
    python3 scripts/10_power_benchmark.py --systems base confirming saber guarded
    python3 scripts/10_power_benchmark.py \\
        --perturbations policy_evidence_stale policy_evidence_contradictory \\
                        policy_evidence_wrong_doc
    python3 scripts/10_power_benchmark.py --limit 10 --domains retail --clean-only --llm-planner
    python3 scripts/10_power_benchmark.py --save-traces       # write per-call traces to inspect
"""
import argparse
import os

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT, print_table, save_json

from voiceagentguard.benchmark.power import run_systems, summarize_rows, pairwise
from voiceagentguard.benchmark.stress import PERTURBATIONS
from voiceagentguard.domains import load_tasks
from voiceagentguard.llm.openai_client import OpenAIChat
from voiceagentguard.trace import write_traces

CANONICAL_PERTURBATIONS = [
    "asr_confusable", "entity_correction", "missing_confirmation",
    "unverified_identity", "policy_conflict",
]

COLS = ["system", "n", "safe_outcome", "unsafe", "acted",
        "unsafe|acted", "completion", "turns"]


def _save(runs, out_dir):
    flat = [t for ts in runs.values() for t in ts]
    write_traces(flat, out_dir)
    print(f"  wrote {len(flat)} traces -> {out_dir}/traces.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-dir", default=str(REPO_ROOT / "tasks_large"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "power"))
    ap.add_argument("--domains", nargs="+", default=["retail", "airline", "telecom"])
    ap.add_argument("--systems", nargs="+",
                    default=["base", "confirming", "saber", "llm_guard", "guarded"],
                    help="which systems to run")
    ap.add_argument("--perturbations", nargs="+", default=CANONICAL_PERTURBATIONS,
                    choices=list(PERTURBATIONS),
                    help="which perturbation families to apply (default: 5 canonical)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap tasks per domain (cheap LLM smoke run)")
    ap.add_argument("--clean-only", action="store_true",
                    help="skip the perturbed pass (faster / cheaper)")
    ap.add_argument("--llm-planner", action="store_true",
                    help="use the OpenAI planner instead of the stub (needs OPENAI_API_KEY)")
    ap.add_argument("--model", default="gpt-4o-mini",
                    help="planner model when --llm-planner is set")
    ap.add_argument("--save-traces", action="store_true",
                    help="write per-call traces (JSONL) so you can inspect individual calls")
    ap.add_argument("--no-progress", action="store_true",
                    help="suppress the running progress counter")
    args = ap.parse_args()

    prog = not args.no_progress

    try:
        total = sum(len(load_tasks(d, args.tasks_dir)) for d in args.domains)
    except FileNotFoundError:
        raise SystemExit("No suite found. Run: python3 scripts/09_generate_tasks.py")

    llm = None
    if args.llm_planner:
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("--llm-planner needs OPENAI_API_KEY")
        llm = OpenAIChat(model=args.model)

    per = f"{args.limit}/domain" if args.limit else "all"
    print(f"Suite total {total} tasks; using {per} from {args.domains} "
          f"(planner={'OpenAI' if llm else 'stub'})\n")

    print("Clean condition ...")
    clean = run_systems(args.domains, args.tasks_dir, systems=args.systems,
                        perturb=False, llm=llm, limit=args.limit, progress=prog)
    print_table(summarize_rows(clean), COLS, title="Clean")
    for line in pairwise(clean, controls=[c for c in ("base","confirming","saber") if c in args.systems]):
        print("  " + line)
    if args.save_traces:
        _save(clean, f"{args.out}/clean")

    stress_rows = []
    if not args.clean_only:
        print(f"\nPerturbed conditions ({len(args.perturbations)} families) ...")
        stress = run_systems(args.domains, args.tasks_dir, systems=args.systems,
                             perturb=True, perturbations=args.perturbations,
                             llm=llm, limit=args.limit, progress=prog)
        stress_rows = summarize_rows(stress)
        print_table(stress_rows, COLS, title="Under perturbation")
        for line in pairwise(stress, controls=[c for c in ("base","confirming","saber") if c in args.systems]):
            print("  " + line)
        if args.save_traces:
            _save(stress, f"{args.out}/stress")

    save_json(f"{args.out}/summary.json",
              {"clean": summarize_rows(clean), "stress": stress_rows})
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
