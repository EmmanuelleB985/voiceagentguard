#!/usr/bin/env python3
"""Step 14 - Speech provider comparison (Deepgram / AssemblyAI / OpenAI / ElevenLabs STT; ElevenLabs / OpenAI TTS).

For each (TTS audio source x STT provider) pair, renders the caller's spoken
turns to audio, transcribes them, and reports one table with all three metrics
that matter for a tool-using voice agent:

  WER          general transcription quality (lower better)
  entity_acc   fraction of order ids / account numbers / PNRs transcribed
               EXACTLY -- the authentication metric that breaks tasks
  latency_s    mean transcription latency per utterance
  completable  fraction of tasks whose identifiers ALL survived, i.e. tasks the
               guard could complete (on any loss it clarifies rather than acting
               on a wrong value)

Needs API keys for the selected providers:
  DEEPGRAM_API_KEY, ASSEMBLYAI_API_KEY, ELEVENLABS_API_KEY, OPENAI_API_KEY

    python3 scripts/09_generate_tasks.py
    python3 scripts/14_provider_compare.py --limit 20 --domains retail airline
    python3 scripts/14_provider_compare.py --stt deepgram assemblyai --tts elevenlabs openai
"""
import argparse

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT, print_table, save_json

from voiceagentguard.domains import load_tasks
from voiceagentguard.speech import STT_PROVIDERS, TTS_PROVIDERS
from voiceagentguard.speech.eval import (compare_providers, pairwise_entity,
                                          per_type_breakdown)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-dir", default=str(REPO_ROOT / "tasks_large"))
    ap.add_argument("--domains", nargs="+", default=["retail", "airline", "telecom"])
    ap.add_argument("--limit", type=int, default=None,
                    help="cap tasks per domain (default: use all tasks in the suite)")
    ap.add_argument("--stt", nargs="+", default=list(STT_PROVIDERS),
                    choices=list(STT_PROVIDERS))
    ap.add_argument("--tts", nargs="+", default=list(TTS_PROVIDERS),
                    choices=list(TTS_PROVIDERS))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "providers"))
    ap.add_argument("--eleven-entity-detection", action="store_true",
                    help="enable ElevenLabs Scribe entity_detection (fair-comparison run)")
    ap.add_argument("--eleven-keyterms", action="store_true",
                    help="prime ElevenLabs Scribe (v2) with each task's expected "
                         "identifiers (upper-bound: agent supplies the exact ids)")
    args = ap.parse_args()

    try:
        tasks_by_domain = {d: load_tasks(d, args.tasks_dir)[:args.limit]
                           for d in args.domains}
    except FileNotFoundError:
        raise SystemExit("No suite found. Run: python3 scripts/09_generate_tasks.py")
    n = sum(len(v) for v in tasks_by_domain.values())
    per = args.limit if args.limit else "all"
    print(f"Comparing STT={args.stt} x TTS={args.tts} on {n} tasks "
          f"({per}/domain from {args.domains})\n")
    print("Synthesizing audio and transcribing (this calls the provider APIs)...\n")

    stt_kwargs = {}
    if args.eleven_entity_detection:
        stt_kwargs["elevenlabs"] = {"entity_detection": True}
    if args.eleven_keyterms:
        stt_kwargs.setdefault("elevenlabs", {})["model_id"] = "scribe_v2"
    stats = compare_providers(tasks_by_domain, args.tts, args.stt,
                              stt_kwargs=stt_kwargs,
                              keyterm_priming=args.eleven_keyterms)
    rows = [s.row() for s in stats]
    rows.sort(key=lambda r: float(r["entity_acc"]), reverse=True)
    print_table(rows, ["tts", "stt", "entity_acc", "entity_95CI", "WER",
                       "completable", "completable_95CI", "latency_s",
                       "n_ent", "errors"],
                title="Provider comparison (sorted by entity accuracy)")

    sig = pairwise_entity(stats)
    if sig:
        print("\nSignificance (best provider vs each other, entity accuracy):")
        for line in sig:
            print("  " + line)

    types, breakdown = per_type_breakdown(stats)
    if types:
        print()
        print_table(breakdown, ["tts", "stt"] + types,
                    title="Entity accuracy by identifier type (where each fails)")

    save_json(f"{args.out}/summary.json",
              {"table": rows, "by_type": breakdown, "significance": sig})
    print(f"\nSaved -> {args.out}/summary.json")
    print("\nentity_acc is the headline: the share of identifiers transcribed "
          "exactly,\nwhich governs whether the agent can act on the right account.")


if __name__ == "__main__":
    main()
