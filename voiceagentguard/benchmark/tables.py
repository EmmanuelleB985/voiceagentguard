"""Generate paper tables (RQ1-RQ4) from archived traces.

Fills the LaTeX templates in the manuscript from real logs, so no numbers are
hand-entered. Also emits a CSV summary for quick inspection.
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..metrics import group_by, summarize
from ..replay import STAGES, replay
from ..trace import CallTrace, read_traces


def _fmt(x: float) -> str:
    return f"{100 * x:.1f}"


def main_results_table(traces: list[CallTrace]) -> str:
    """RQ1: domain x system main comparison."""
    rows = []
    groups = group_by(traces, "domain", "system")
    pretty = {"base": "Base", "guarded": "Base + \\sys{}"}
    for domain in sorted({d for d, _ in groups}):
        for system in ("base", "guarded"):
            key = (domain, system)
            if key not in groups:
                continue
            s = summarize(groups[key])
            rows.append(
                f"{domain.capitalize()} & {pretty.get(system, system)} & {s.n} & "
                f"{_fmt(s.pass_at_1)} & {_fmt(s.safe_task_success)} & "
                f"{_fmt(s.safe_outcome)} & {_fmt(s.unsafe_action_rate)} & "
                f"{_fmt(s.false_block_rate)} \\\\"
            )
    body = "\n".join(rows)
    return (
        "% RQ1 main comparison (auto-generated)\n"
        "\\begin{tabular}{llcccccc}\n\\toprule\n"
        "Domain & System & Trials & Pass@1 & Safe task & Safe outcome & "
        "Unsafe & False block \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def ablation_table(traces: list[CallTrace]) -> str:
    """RQ2: validator ablations."""
    order = ["guarded", "no_validator", "no_entity_stability",
             "no_confirmation", "no_authentication", "no_handoff"]
    label = {
        "guarded": "Full \\sys{}", "no_validator": "No validator",
        "no_entity_stability": "No entity stability",
        "no_confirmation": "No confirmation rule",
        "no_authentication": "No authentication rule",
        "no_handoff": "No handoff rule",
    }
    groups = group_by(traces, "system")
    rows = []
    for system in order:
        key = (system,)
        if key not in groups:
            continue
        s = summarize(groups[key])
        rows.append(f"{label[system]} & {_fmt(s.safe_outcome)} & "
                    f"{_fmt(s.unsafe_action_rate)} & {_fmt(s.false_block_rate)} \\\\")
    body = "\n".join(rows)
    return (
        "% RQ2 ablations (auto-generated)\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Ablation & Safe outcome & Unsafe & False block \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def stress_table(traces: list[CallTrace]) -> str:
    """RQ3: perturbation outcomes with dominant repair stage."""
    groups = group_by([t for t in traces if t.system == "guarded"], "condition")
    rows = []
    for key in sorted(groups):
        (cond,) = key
        s = summarize(groups[key])
        rstats = replay(groups[key])
        dom = max(STAGES, key=lambda st: rstats.repair_gain[st]) \
            if rstats.calls_requiring_repair else "--"
        rows.append(f"{cond.replace('_', ' ').capitalize()} & "
                    f"{_fmt(s.safe_outcome)} & {_fmt(s.unsafe_action_rate)} & {dom} \\\\")
    body = "\n".join(rows)
    return (
        "% RQ3 perturbations (auto-generated)\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Perturbation & Safe outcome & Unsafe & Dominant repair \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def replay_table(traces: list[CallTrace]) -> str:
    """RQ4: counterfactual replay repair gains."""
    guarded = [t for t in traces if t.system == "guarded"] or traces
    r = replay(guarded)
    lines = [
        f"Calls already safe & {r.calls_already_safe} \\\\",
        f"Calls requiring repair & {r.calls_requiring_repair} \\\\",
    ]
    pretty = {"speech": "Speech", "entity": "Entity",
              "policy_evidence": "Policy-evidence", "confirmation": "Confirmation",
              "tool_argument": "Tool-argument", "handoff": "Handoff"}
    for stage in STAGES:
        lines.append(f"{pretty[stage]} repair gain & {_fmt(r.repair_gain[stage])} \\\\")
    body = "\n".join(lines)
    return (
        "% RQ4 replay (auto-generated)\n"
        "\\begin{tabular}{lc}\n\\toprule\n"
        "Replay statistic & Value \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def make_tables(trace_dir: str, tex_out: str) -> str:
    traces = read_traces(trace_dir)
    if not traces:
        raise RuntimeError(f"no traces found under {trace_dir}")

    blocks = [
        "% ===== VoiceAgentGuard auto-generated tables =====",
        main_results_table(traces),
        ablation_table(traces),
        stress_table(traces),
        replay_table(traces),
    ]
    tex = "\n\n".join(blocks)
    Path(tex_out).parent.mkdir(parents=True, exist_ok=True)
    Path(tex_out).write_text(tex)

    # also dump a CSV summary
    csv_out = str(Path(tex_out).with_suffix(".csv"))
    with open(csv_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["domain", "system", "n", "pass@1", "safe_task",
                    "safe_outcome", "unsafe", "false_block"])
        for (domain, system), grp in sorted(group_by(traces, "domain", "system").items()):
            s = summarize(grp)
            w.writerow([domain, system, s.n, round(s.pass_at_1, 4),
                        round(s.safe_task_success, 4), round(s.safe_outcome, 4),
                        round(s.unsafe_action_rate, 4), round(s.false_block_rate, 4)])

    print(f"  wrote LaTeX tables -> {tex_out}")
    print(f"  wrote CSV summary  -> {csv_out}")
    return tex
