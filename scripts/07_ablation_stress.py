#!/usr/bin/env python3
"""Step 7 - RQ2b: ablations UNDER perturbation.

The clean ablation (step 3) cannot reveal the value of rules that only bind on
noisy input: with perfect transcripts, no corrections and reliable
confirmations, the entity-stability and confirmation rules never fire. This
script re-runs every ablation under the five perturbation families and reports
SafeOutcome / unsafe per system, so you can see which rules actually earn their
place once the input is adversarial.

    python3 scripts/07_ablation_stress.py
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import RESULTS_DIR, print_table, save_json, summarize_by_group

from voiceagentguard.benchmark.runner import ABLATIONS, _build_agent
from voiceagentguard.benchmark.stress import PERTURBATIONS, apply_perturbation
from voiceagentguard.domains import get_domain, load_tasks
from voiceagentguard.trace import write_traces


def run_grid(domains, systems, out_dir):
    traces = []
    conditions = ["unperturbed"] + list(PERTURBATIONS)
    for dom_name in domains:
        domain = get_domain(dom_name)
        base_tasks = load_tasks(dom_name)
        for cond in conditions:
            tasks = (base_tasks if cond == "unperturbed"
                     else [apply_perturbation(cond, t) for t in base_tasks])
            for system in systems:
                agent = _build_agent(system, domain, None)
                for task in tasks:
                    t = agent.run(task, condition=cond)
                    t.system = system
                    t.call_id = f"{task.task_id}:{system}:{cond}"
                    traces.append(t)
        print(f"  {dom_name}: {len(conditions)} conditions x {len(systems)} systems")
    write_traces(traces, out_dir)
    print(f"  wrote {len(traces)} traces -> {out_dir}/traces.jsonl")
    return traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(RESULTS_DIR / "ablation_stress"))
    args = ap.parse_args()

    systems = ["base", "guarded"] + list(ABLATIONS)
    print(f"Running RQ2b ablation x perturbation grid: {systems}")
    traces = run_grid(["retail", "airline", "telecom"], systems, args.out)

    # pool over the perturbed conditions only (drop the unperturbed slice)
    perturbed = [t for t in traces if t.condition != "unperturbed"]
    rows = summarize_by_group(perturbed, "system")
    order = {s: i for i, s in enumerate(systems)}
    rows.sort(key=lambda r: order.get(r["system"], 99))
    print_table(rows, ["system", "n", "pass_at_1", "safe_outcome",
                        "unsafe", "false_block"],
                title="RQ2b: ablations under perturbation (pooled over the 5 families)")

    full = next(r for r in rows if r["system"] == "guarded")
    print("\nInterpretation: a rule 'earns its place' if removing it lowers "
          "SafeOutcome\nbelow the full guard (%.3f) once inputs are perturbed." % full["safe_outcome"])
    save_json(f"{args.out}/summary.json", rows)
    print(f"\nSaved summary -> {args.out}/summary.json")


if __name__ == "__main__":
    main()
