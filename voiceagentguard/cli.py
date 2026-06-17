"""`vag` command-line interface.

Example commands:

    vag run-benchmark --mode text --domains retail airline telecom \\
        --systems base guarded --trials 5 --out results/text
    vag run-benchmark --mode voice --conditions clean realistic \\
        --systems base guarded --out results/voice
    vag stress-test --perturbations asr_confusable entity_correction \\
        missing_confirmation unverified_identity policy_conflict --out results/stress
    vag replay --trace-dir results --out results/replay.csv
    vag make-paper-tables --trace-dir results --tex tables/generated.tex
"""
from __future__ import annotations

import argparse
import sys

from .benchmark import (
    RunConfig, StressConfig, make_tables, run_benchmark, run_stress, ABLATIONS,
)
from .benchmark.stress import PERTURBATIONS
from .domains import available_domains
from .metrics import group_by, summarize
from .replay import run_replay
from .trace import read_traces


def _print_summary(traces) -> None:
    print("\n  summary (safe_outcome / unsafe / pass@1):")
    for (domain, system), grp in sorted(group_by(traces, "domain", "system").items()):
        s = summarize(grp)
        print(f"    {domain:<8} {system:<20} "
              f"safe={s.safe_outcome:.2f}  unsafe={s.unsafe_action_rate:.2f}  "
              f"pass@1={s.pass_at_1:.2f}  (n={s.n})")


def cmd_run_benchmark(args: argparse.Namespace) -> int:
    if args.mode == "text":
        conditions = ["text"]
    else:
        conditions = args.conditions or ["clean", "realistic"]
    cfg = RunConfig(
        domains=args.domains, systems=args.systems, conditions=conditions,
        trials=args.trials, tasks_dir=args.tasks_dir, out_dir=args.out,
        use_llm_planner=args.llm_planner, use_llm_user=args.llm_user,
        planner_model=args.model,
    )
    print(f"[run-benchmark] mode={args.mode} domains={args.domains} "
          f"systems={args.systems} conditions={conditions} trials={args.trials}")
    traces = run_benchmark(cfg)
    _print_summary(traces)
    return 0


def cmd_stress_test(args: argparse.Namespace) -> int:
    cfg = StressConfig(
        domains=args.domains, perturbations=args.perturbations,
        systems=args.systems, tasks_dir=args.tasks_dir, out_dir=args.out,
        trials=args.trials,
    )
    print(f"[stress-test] perturbations={args.perturbations} systems={args.systems}")
    traces = run_stress(cfg)
    _print_summary(traces)
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    print(f"[replay] trace-dir={args.trace_dir}")
    stats = run_replay(args.trace_dir, args.out)
    for k, v in stats.rows():
        print(f"    {k}: {v}")
    return 0


def cmd_make_tables(args: argparse.Namespace) -> int:
    print(f"[make-paper-tables] trace-dir={args.trace_dir}")
    make_tables(args.trace_dir, args.tex)
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    traces = read_traces(args.trace_dir)
    if not traces:
        print(f"no traces under {args.trace_dir}")
        return 1
    _print_summary(traces)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vag", description="VoiceAgentGuard CLI")
    sub = p.add_subparsers(dest="command", required=True)
    all_domains = available_domains()

    rb = sub.add_parser("run-benchmark", help="run text/voice benchmark")
    rb.add_argument("--mode", choices=["text", "voice"], default="text")
    rb.add_argument("--domains", nargs="+", default=all_domains, choices=all_domains)
    rb.add_argument("--systems", nargs="+",
                    default=["base", "guarded"],
                    help="base, guarded, or ablation: " + ", ".join(ABLATIONS))
    rb.add_argument("--conditions", nargs="+", default=None,
                    help="voice conditions, e.g. clean realistic")
    rb.add_argument("--trials", type=int, default=1)
    rb.add_argument("--tasks-dir", default="tasks")
    rb.add_argument("--out", default="results/text")
    rb.add_argument("--llm-planner", action="store_true",
                    help="use the OpenAI planner (needs OPENAI_API_KEY)")
    rb.add_argument("--llm-user", action="store_true",
                    help="use the OpenAI user simulator (needs OPENAI_API_KEY)")
    rb.add_argument("--model", default="gpt-4o-mini")
    rb.set_defaults(func=cmd_run_benchmark)

    st = sub.add_parser("stress-test", help="run controlled safety perturbations")
    st.add_argument("--domains", nargs="+", default=all_domains, choices=all_domains)
    st.add_argument("--perturbations", nargs="+",
                    default=list(PERTURBATIONS), choices=list(PERTURBATIONS))
    st.add_argument("--systems", nargs="+", default=["base", "guarded"])
    st.add_argument("--trials", type=int, default=1)
    st.add_argument("--tasks-dir", default="tasks")
    st.add_argument("--out", default="results/stress")
    st.set_defaults(func=cmd_stress_test)

    rp = sub.add_parser("replay", help="counterfactual replay / repair gain")
    rp.add_argument("--trace-dir", default="results")
    rp.add_argument("--out", default="results/replay.csv")
    rp.set_defaults(func=cmd_replay)

    mt = sub.add_parser("make-paper-tables", help="emit LaTeX tables from traces")
    mt.add_argument("--trace-dir", default="results")
    mt.add_argument("--tex", default="tables/generated.tex")
    mt.set_defaults(func=cmd_make_tables)

    sm = sub.add_parser("summarize", help="print metric summary for a trace dir")
    sm.add_argument("--trace-dir", default="results")
    sm.set_defaults(func=cmd_summarize)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
