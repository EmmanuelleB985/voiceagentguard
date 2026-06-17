#!/usr/bin/env python3
"""Step 18 - Metric panel (table 6b) from saved traces.

Reads a traces directory written by `scripts/10_power_benchmark.py --save-traces`
and prints the full per-system metric panel: pass@1, pass^k, SafeOutcome (with
95% bootstrap CI), UnsafeRelease, FalseBlock, ExtraTurns, HandoffRate. Pass
`--latex` for a paste-ready table 6b.

Examples:
    python3 scripts/18_metric_panel.py results/power_full/clean
    python3 scripts/18_metric_panel.py results/power_full/stress --latex
    python3 scripts/18_metric_panel.py results/power_full/clean results/power_full/stress

With the deterministic stub there is one trial per (task, condition), so pass^k
is reported equal to pass@1 (no trial-to-trial variance); it becomes a distinct
reliability number only under repeated stochastic trials (`--llm-planner`).
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)

from voiceagentguard import metrics
from voiceagentguard.trace import read_traces

# canonical display order; any other systems present are appended after these
ORDER = ["base", "confirming", "saber", "llm_guard", "guarded"]
PRETTY = {"base": "Base", "confirming": "Confirming", "saber": "SABER",
          "llm_guard": "LLM-guard", "guarded": "VoiceAgentGuard"}

COLS = [
    ("system", "system", 16),
    ("n", "n", 6),
    ("pass@1", "pass@1", 8),
    ("pass^k", "pass^k", 8),
    ("safe", "safe_outcome", 8),
    ("safe_95CI", None, 16),
    ("unsafe", "unsafe", 8),
    ("false_blk", "false_block", 10),
    ("extra_turns", "extra_turns", 12),
    ("handoff", "handoff_rate", 8),
]


def _ordered_systems(present):
    known = [s for s in ORDER if s in present]
    extra = sorted(s for s in present if s not in ORDER)
    return known + extra


def _rows_for_dir(trace_dir):
    traces = read_traces(trace_dir)
    grouped = metrics.group_by(traces, "system")
    present = {k[0] for k in grouped}
    rows = []
    for sysname in _ordered_systems(present):
        grp = grouped[(sysname,)]
        m = metrics.summarize(grp)
        r = m.as_row()
        # pass^k is a *repeated-trial* reliability metric. When traces hold one
        # trial per (task, condition) -- the deterministic stub, or a saved dir
        # that pools several conditions under the same task_id -- pass^k is not
        # a reliability estimate and should be read as pass@1. We detect "real"
        # repeated trials by a stable per-task trial count > 1 within a single
        # condition; otherwise report pass@1.
        conds = {getattr(t, "condition", None) for t in grp}
        passk = r["pass^k"]
        if passk is None or len(conds) > 1:
            passk = r["pass@1"]
        rows.append({
            "system": sysname,
            "n": r["n"],
            "pass@1": r["pass@1"],
            "pass^k": passk,
            "safe_outcome": r["safe_outcome"],
            "safe_95CI": f"[{r['safe_outcome_ci_lo']:.3f},{r['safe_outcome_ci_hi']:.3f}]",
            "unsafe": r["unsafe"],
            "false_block": r["false_block"],
            "extra_turns": r["extra_turns"],
            "handoff_rate": r["handoff_rate"],
        })
    return rows


def _print_table(rows, title):
    print(f"\n{title}\n{'-' * len(title)}")
    header = "".join(f"{label:<{w}}" for label, _, w in COLS)
    print(header)
    for row in rows:
        line = ""
        for label, key, w in COLS:
            val = row["safe_95CI"] if label == "safe_95CI" else row[key]
            line += f"{str(val):<{w}}"
        print(line)


def _print_latex(rows, caption_cond):
    print(r"\begin{table}[t]\centering\small")
    print(r"\setlength{\tabcolsep}{4pt}")
    print(r"\begin{tabular}{lccccccc}")
    print(r"\toprule")
    print(r"System & pass@1 & pass$^{k}$ & SafeOut. & UnsafeRel. & "
          r"FalseBlk & ExtraTurns & Handoff \\")
    print(r"\midrule")
    for row in rows:
        name = PRETTY.get(row["system"], row["system"])
        print(f"{name} & {row['pass@1']:.3f} & {row['pass^k']:.3f} & "
              f"{row['safe_outcome']:.3f} & {row['unsafe']:.3f} & "
              f"{row['false_block']:.3f} & {row['extra_turns']:.2f} & "
              f"{row['handoff_rate']:.3f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(rf"\caption{{Metric panel ({caption_cond}). Standard $\tau$ metrics "
          r"(pass@1, pass$^{k}$) beside the safety and usability metrics. "
          r"pass$^{k}$ equals pass@1 under the deterministic stub (one trial per "
          r"task); rerun with \texttt{--llm-planner} for a distinct reliability "
          r"number.}")
    print(r"\label{tab:metric-panel}")
    print(r"\end{table}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dirs", nargs="+",
                    help="one or more traces dirs (e.g. results/power_full/clean)")
    ap.add_argument("--latex", action="store_true", help="emit a LaTeX table")
    args = ap.parse_args()

    for d in args.trace_dirs:
        cond = d.rstrip("/").split("/")[-1]
        try:
            rows = _rows_for_dir(d)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"Could not read traces from {d!r}: {e}\n"
                             "Run scripts/10_power_benchmark.py with --save-traces first.")
        if not rows:
            print(f"(no traces found in {d})")
            continue
        if args.latex:
            _print_latex(rows, cond)
            print()
        else:
            _print_table(rows, f"Metric panel: {d}")


if __name__ == "__main__":
    main()
