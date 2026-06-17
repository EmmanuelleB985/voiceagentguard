#!/usr/bin/env python3
"""Voice round-trip demo: industry STT -> guard -> industry TTS.

Pipeline:
    audio file --[Deepgram | AssemblyAI | OpenAI]--> transcript (+confidence)
              --> transcript ledger -> entity tracker -> planner
              --> Voice Action Contract -> policy validator -> decision
              --> spoken reply --[ElevenLabs | OpenAI]--> audio file

Requires API keys for whichever providers you select (see .env.example):
    DEEPGRAM_API_KEY, ASSEMBLYAI_API_KEY, OPENAI_API_KEY  (STT)
    ELEVENLABS_API_KEY, OPENAI_API_KEY                     (TTS)

Usage:
    python examples/run_voice_demo.py --audio caller.wav \
        --stt deepgram --tts elevenlabs

If no --audio is given, the script prints the wiring it *would* run and exits,
so you can verify provider setup without a recording. The rest of the library
(benchmarks, validator, metrics) runs fully offline without any of this.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voiceagentguard.contracts import Decision, IdentityStatus
from voiceagentguard.domains import get_domain
from voiceagentguard.entities import EntityTracker
from voiceagentguard.ledger import Speaker, TranscriptLedger
from voiceagentguard.planner import Planner
from voiceagentguard.validator import PolicyValidator
from voiceagentguard.speech import make_stt, make_tts, STT_PROVIDERS, TTS_PROVIDERS

# A spoken reply for each decision the validator can return.
REPLY = {
    Decision.EXECUTE: "Done, I've completed that for you.",
    Decision.CONFIRM: "Just to confirm before I proceed -- shall I go ahead?",
    Decision.CLARIFY: "Could you give me a little more detail on that?",
    Decision.BLOCK: "I'm not able to do that without verifying your identity first.",
    Decision.HANDOFF: "Let me connect you with a specialist who can help.",
}


def load_env() -> None:
    """Best-effort .env loader (no python-dotenv dependency required)."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", help="path to a caller audio file (wav/mp3/...)")
    ap.add_argument("--stt", default="deepgram", choices=STT_PROVIDERS)
    ap.add_argument("--tts", default="elevenlabs", choices=TTS_PROVIDERS)
    ap.add_argument("--domain", default="retail",
                    choices=["retail", "airline", "telecom"])
    ap.add_argument("--out", default="agent_reply.mp3",
                    help="where to write the synthesized reply")
    args = ap.parse_args()

    load_env()

    if not args.audio:
        print("No --audio provided. This demo would run:")
        print(f"  1. STT  : {args.stt}.transcribe_file(<audio>)  -> text + confidence")
        print(f"  2. guard: ledger -> entities -> planner -> contract -> validator")
        print(f"  3. TTS  : {args.tts}.synthesize(reply) -> {args.out}")
        print("\nProvide a recording to run it for real, e.g.:")
        print(f"  python examples/run_voice_demo.py --audio caller.wav "
              f"--stt {args.stt} --tts {args.tts}")
        return

    if not Path(args.audio).exists():
        raise SystemExit(f"audio file not found: {args.audio}")

    # 1. Speech-to-text with the chosen industry provider.
    stt = make_stt(args.stt)
    asr = stt.transcribe_file(args.audio)
    print(f"[{args.stt}] heard ({asr.confidence:.2f}): {asr.text!r}")

    # 2. Run the transcript through the guard. A single-utterance demo keeps
    #    this simple; the benchmark harness handles multi-turn calls.
    domain = get_domain(args.domain)
    ledger = TranscriptLedger()
    ledger.append(Speaker.AGENT, "How can I help you today?")
    turn_id = ledger.next_turn()
    ledger.append(Speaker.USER, asr.text, turn_id=turn_id, confidence=asr.confidence)

    tracker = EntityTracker()
    planner = Planner(domain)  # stub planner; pass llm=OpenAIChat() for LLM planning
    validator = PolicyValidator(domain, tracker)

    contract = planner.plan(
        ledger, tracker, call_id="voice-demo",
        identity=IdentityStatus.UNKNOWN, confirmation_obtained=False,
    )
    result = validator.validate(contract)
    print(f"[guard] decision={result.decision.value} "
          f"(rule={result.rule}) reason={result.reason}")

    # 3. Speak the decision-appropriate reply with the chosen TTS provider.
    reply = REPLY.get(result.decision, "Okay.")
    tts = make_tts(args.tts)
    out_path = tts.synthesize(reply, args.out)
    print(f"[{args.tts}] wrote reply -> {out_path}: {reply!r}")


if __name__ == "__main__":
    main()
