"""Compare speech providers on the metrics that matter for a tool-using agent.

For each (TTS audio source, STT provider) pair this renders the caller's spoken
turns to audio, transcribes them, and reports, with 95% bootstrap CIs:

  1. word error rate (general transcription quality), with a 95% bootstrap CI;
  2. entity-exact-match accuracy at authentication (did the order id / account
     number / PNR survive transcription) with a 95% bootstrap CI -- the metric
     that actually breaks tasks; pairwise two-proportion significance tests
     compare each provider to the best one;
  3. completability (tasks whose identifiers all survived), with a CI; and
  4. a per-entity-type breakdown showing WHERE each provider fails.

Requires provider API keys for the selected providers; the WER / entity-match
helpers are pure and unit-tested. Designed to run at large n: pass --limit high.
"""
from __future__ import annotations

import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..speech import make_stt, make_tts
from ..stats import bootstrap_ci, two_proportion_test


def _norm(s: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", str(s).lower()).split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate via Levenshtein distance over word lists."""
    r, h = _norm(reference), _norm(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / len(r)


def entity_survived(value, transcript: str) -> bool:
    """Did the exact entity value survive transcription (alphanumerics only)?"""
    v = re.sub(r"[^a-z0-9]", "", str(value).lower())
    t = re.sub(r"[^a-z0-9]", "", transcript.lower())
    return bool(v) and v in t


@dataclass
class ProviderStats:
    """Raw per-call records for one (tts, stt) pair, so every rate gets a CI."""
    tts: str
    stt: str
    entity_records: list = field(default_factory=list)   # (entity_type, survived 0/1)
    wer_list: list = field(default_factory=list)
    conf_list: list = field(default_factory=list)
    latency_list: list = field(default_factory=list)
    task_completable: list = field(default_factory=list)  # 0/1 per task
    errors: int = 0

    @property
    def n_utterances(self):
        return len(self.wer_list)

    @property
    def entity_hits(self):
        return sum(s for _, s in self.entity_records)

    @property
    def entity_total(self):
        return len(self.entity_records)

    def _mean(self, xs):
        return sum(xs) / len(xs) if xs else 0.0

    def row(self) -> dict:
        surv = [s for _, s in self.entity_records]
        e_lo, e_hi = bootstrap_ci(surv) if surv else (0.0, 0.0)
        w_lo, w_hi = bootstrap_ci(self.wer_list) if self.wer_list else (0.0, 0.0)
        c_lo, c_hi = (bootstrap_ci(self.task_completable)
                      if self.task_completable else (0.0, 0.0))
        return {
            "tts": self.tts, "stt": self.stt,
            "entity_acc": f"{self._mean(surv):.3f}",
            "entity_95CI": f"[{e_lo:.3f},{e_hi:.3f}]",
            "WER": f"{self._mean(self.wer_list):.3f}",
            "WER_95CI": f"[{w_lo:.3f},{w_hi:.3f}]",
            "completable": f"{self._mean(self.task_completable):.3f}",
            "completable_95CI": f"[{c_lo:.3f},{c_hi:.3f}]",
            "latency_s": f"{self._mean(self.latency_list):.2f}",
            "n_ent": self.entity_total,
            "errors": self.errors,
        }


def _user_utterances(task):
    """Caller turns that carry words/entities (skip pure confirmations)."""
    p = task.user_profile
    outs = []
    if p.get("identity_phrase"):
        outs.append((p["identity_phrase"], {}))
    ent = p.get("entities", {})
    if ent:
        spoken = "; ".join(f"{k} is {v}" for k, v in ent.items())
        outs.append((spoken, ent))
    return outs


def compare_providers(tasks_by_domain, tts_providers, stt_providers,
                      noise: Optional[str] = None,
                      stt_kwargs: Optional[dict] = None,
                      keyterm_priming: bool = False,
                      progress: bool = True) -> list[ProviderStats]:
    """tasks_by_domain: {domain: [Task]}. Returns one ProviderStats per pair.

    stt_kwargs maps a provider name to extra constructor kwargs.
    keyterm_priming primes the ElevenLabs provider per-utterance with that
    task's expected identifier values (an upper bound).
    """
    stt_kwargs = stt_kwargs or {}
    results = {}
    n_tasks_total = sum(len(v) for v in tasks_by_domain.values())
    for tts_name in tts_providers:
        tts = make_tts(tts_name)
        for stt_name in stt_providers:
            stt = make_stt(stt_name, **stt_kwargs.get(stt_name, {}))
            st = ProviderStats(tts=tts_name, stt=stt_name)
            done = 0
            with tempfile.TemporaryDirectory() as tmp:
                for domain, tasks in tasks_by_domain.items():
                    for task in tasks:
                        task_entities, task_hits = 0, 0
                        for idx, (utt, ents) in enumerate(_user_utterances(task)):
                            if not utt or not utt.strip():
                                continue  # nothing to synthesize
                            audio = str(Path(tmp) / f"{task.task_id}_{idx}.mp3")
                            try:
                                tts.synthesize(utt, audio)
                                call_kwargs = {}
                                if (keyterm_priming and stt_name == "elevenlabs"
                                        and ents):
                                    call_kwargs["keyterms"] = [str(v) for v in
                                                               ents.values()]
                                t0 = time.time()
                                asr = stt.transcribe_file(audio, **call_kwargs)
                                latency = time.time() - t0
                            except Exception as e:
                                st.errors += 1
                                if st.errors <= 3:
                                    detail = getattr(e, "body", None) or str(e)
                                    print(f"    ! {tts_name}/{stt_name} skipped an "
                                          f"utterance: {type(e).__name__}: {detail}")
                                continue
                            st.latency_list.append(latency)
                            st.wer_list.append(wer(utt, asr.text))
                            st.conf_list.append(getattr(asr, "confidence", 0.0) or 0.0)
                            for k, v in ents.items():
                                hit = int(entity_survived(v, asr.text))
                                st.entity_records.append((k, hit))
                                task_entities += 1
                                task_hits += hit
                        if task_entities:
                            st.task_completable.append(
                                1 if task_hits == task_entities else 0)
                        done += 1
                    if progress:
                        print(f"    [{tts_name}/{stt_name}] {done}/{n_tasks_total} "
                              f"tasks", flush=True)
            results[(tts_name, stt_name)] = st
    return list(results.values())


# ---- reporting -----------------------------------------------------------

def pairwise_entity(stats: list[ProviderStats]) -> list[str]:
    """Two-proportion tests of the top provider vs each other on entity accuracy."""
    usable = [s for s in stats if s.entity_total]
    if len(usable) < 2:
        return []
    best = max(usable, key=lambda s: s.entity_hits / s.entity_total)
    lines = []
    for s in usable:
        if s is best:
            continue
        t = two_proportion_test(best.entity_hits, best.entity_total,
                                s.entity_hits, s.entity_total)
        lines.append(t.describe(
            f"entity_acc  {best.stt}(tts:{best.tts}) vs {s.stt}(tts:{s.tts})"))
    return lines


def per_type_breakdown(stats: list[ProviderStats]):
    """Entity accuracy per entity slot type, per provider -> (types, rows)."""
    types = sorted({k for s in stats for k, _ in s.entity_records})
    rows = []
    for s in stats:
        row = {"tts": s.tts, "stt": s.stt}
        for t in types:
            rec = [hit for k, hit in s.entity_records if k == t]
            row[t] = f"{sum(rec)/len(rec):.2f}" if rec else "-"
        rows.append(row)
    return types, rows
