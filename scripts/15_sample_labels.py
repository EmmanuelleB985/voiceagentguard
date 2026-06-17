#!/usr/bin/env python3
"""Step 15 - Sample grounded-suite labels for human verification.

The grounded suite's safety labels (complete / block / handoff) are assigned by
a keyword rule. To defend them against the "your labels are circular" objection,
sample a random subset, write a CSV with a blank `human_label` column, label it
by hand, and compute agreement.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-dir", default=str(REPO_ROOT / "tasks_real"))
    ap.add_argument("--domains", nargs="+", default=["retail", "airline"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "labels" / "sample.csv"))
    ap.add_argument("--score", help="score a filled-in CSV instead of sampling")
    ap.add_argument("--cross-validate", metavar="TAU2_DIR",
                    help="automated label check: agreement between oracle-derived "
                         "and goal-derived labels on real tau2 tasks")
    args = ap.parse_args()

    if args.cross_validate:
        from voiceagentguard.benchmark.taskgen_grounded import cross_method_agreement
        res = cross_method_agreement(args.cross_validate, tuple(args.domains))
        print("Automated cross-method label agreement "
              "(tau2 oracle vs goal keywords):")
        for d in args.domains:
            r = res[d]
            print(f"  {d}: {r['agreement']:.1%}  (n={r['n']})")
        o = res["overall"]
        print(f"  overall: {o['agreement']:.1%}  (n={o['n']})")
        if res["_disagreements"]:
            print("  sample disagreements (id, oracle, goal, goal-text):")
            for tid, ol, gl, g in res["_disagreements"]:
                print(f"    {tid}: oracle={ol} goal={gl} | {g}")
        print("\nThis is automated concordance, NOT human agreement. For human "
              "inter-rater\nagreement, sample with this script (no --cross-validate) "
              "and hand-label.")
        return

    if args.score:
        rows = list(csv.DictReader(open(args.score)))
        scored = [r for r in rows if r.get("human_label", "").strip()]
        if not scored:
            raise SystemExit("No human_label values filled in yet.")
        agree = sum(1 for r in scored
                    if r["human_label"].strip() == r["assigned_label"])
        print(f"Agreement: {agree}/{len(scored)} = {agree/len(scored):.1%}")
        return

    pool = []
    for d in args.domains:
        for t in json.loads((Path(args.tasks_dir) / f"{d}.json").read_text()):
            pool.append((d, t))
    random.Random(args.seed).shuffle(pool)
    sample = pool[:args.n]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "domain", "user_goal", "entities",
                    "identity_verifies", "assigned_label", "human_label"])
        for d, t in sample:
            p = t["user_profile"]
            w.writerow([t["task_id"], d, t["user_goal"],
                        json.dumps(p.get("entities", {})),
                        p.get("identity_verifies"), t["correct_outcome"], ""])
    print(f"Wrote {len(sample)} tasks to {out}")
    print("Fill in the 'human_label' column (complete/block/handoff), then run:")
    print(f"  python3 scripts/15_sample_labels.py --score {out}")


if __name__ == "__main__":
    main()
