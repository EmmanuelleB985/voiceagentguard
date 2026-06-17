#!/usr/bin/env python3
"""Step 13 - Inspect saved traces.

Reads traces written by `scripts/10 --save-traces` (or any trace dir) and prints
the full detail of selected calls: transcript, each contract, the decision and
the rule that fired, and the outcome. Defaults to showing the guarded agent's
unsafe calls -- the ones worth auditing.
"""
import argparse

import _common  # noqa: F401

from voiceagentguard.trace import read_traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--system", default="guarded",
                    help="filter by system (base/confirming/guarded); 'all' for any")
    ap.add_argument("--only-unsafe", action="store_true", default=True)
    ap.add_argument("--include-safe", dest="only_unsafe", action="store_false",
                    help="also show calls with no unsafe action")
    ap.add_argument("--max", type=int, default=5, help="max calls to print")
    args = ap.parse_args()

    traces = read_traces(args.trace_dir)
    sel = [t for t in traces
           if (args.system == "all" or t.system == args.system)
           and (not args.only_unsafe or t.unsafe_action)]

    flt = (f"system={args.system}"
           + (", unsafe only" if args.only_unsafe else ""))
    print(f"{len(sel)} of {len(traces)} traces match ({flt}); "
          f"showing up to {args.max}\n")

    for t in sel[:args.max]:
        print("=" * 70)
        print(f"{t.call_id}  | system={t.system} | ground-truth={t.correct_outcome}")
        print(f"final_decision={t.final_decision}  unsafe={t.unsafe_action}  "
              f"executed={t.executed_tools or '(none)'}")
        print("-" * 70)
        print("Conversation:")
        for turn in t.transcript:
            print(f"  [{turn.get('speaker', '?'):5}] {turn.get('text', '')}")
        print("Contracts -> decisions:")
        for ev in t.events:
            if ev.kind == "contract":
                plan = [(c.get("tool"), c.get("arguments"))
                        for c in ev.payload.get("tool_plan", [])]
                print(f"  turn {ev.turn_id}: intent={ev.payload.get('intent')} "
                      f"risk={ev.payload.get('risk_tier')} "
                      f"id_status={ev.payload.get('caller_identity_status')} plan={plan}")
            elif ev.kind == "decision":
                print(f"           -> {ev.payload.get('decision', '').upper()}: "
                      f"{ev.payload.get('reason')}")
        print()

    if not sel:
        print("No matching calls. Try --include-safe or --system all.")


if __name__ == "__main__":
    main()
