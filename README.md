# VoiceAgentGuard [EMNLP2026 Ind]

**A policy-gated safety layer for full-duplex, tool-using voice agents.** The
agent's intent to call a tool is compiled into a structured **Voice Action
Contract** and checked by a deterministic validator *before* any side effect
happens. Each turn resolves to one of five decisions:

> **execute · clarify · confirm · block · handoff**

The thesis in one line: **safety should be a contract that is validated, not a
"please be careful" instruction in a prompt.** Because the validator is
deterministic and side-effect-free, it can be unit-tested, ablated, and replayed.

Speech and language come from industry APIs — **Deepgram** and **AssemblyAI**
(speech-to-text), **ElevenLabs** (text-to-speech), and **OpenAI** (planner /
user simulator + STT/TTS) — but **every experiment runs offline with no API
keys**, using a deterministic stub planner and scripted caller, so results are
fully reproducible.

![architecture](docs/figures/architecture.svg)

---

## Install

Python ≥ 3.10. The core library has **no dependencies**.

> On macOS, use `python3`/`pip3` — bare `python` is often still Python 2.7,
> which cannot run these scripts. `reproduce_all.sh` auto-detects Python 3.
>
> If `pip` reports `externally-managed-environment` (Homebrew / PEP 668), use a
> virtual environment — inside it, plain `python`/`pip` already mean Python 3:
> ```bash
> python3 -m venv .venv && source .venv/bin/activate
> pip install -e ".[dev]"      # then run scripts with plain `python`
> ```

```bash
git clone <repo> && cd voiceagentguard
pip3 install -e .            # core only — runs every experiment offline
pip3 install -e ".[dev]"     # + pytest (and matplotlib for figures)
pip3 install -e ".[all]"     # + Deepgram, AssemblyAI, ElevenLabs, OpenAI SDKs
```

API keys are only needed for live speech / LLM planning. Copy `.env.example`
to `.env` and fill in whichever providers you want (`DEEPGRAM_API_KEY`,
`ASSEMBLYAI_API_KEY`, `ELEVENLABS_API_KEY`, `OPENAI_API_KEY`).

---

## Reproduce, step by step

Each experiment is a small standalone script in [`scripts/`](scripts/). Run them
in order, or run everything at once:

```bash
bash scripts/reproduce_all.sh         # runs steps 0–6 end to end
```

| step | command | what it does |
|---|---|---|
| 0 | `python3 scripts/00_smoke_test.py` | verify the install and one guarded call |
| 1 | `python3 scripts/01_single_call.py` | walk one call through the guard, turn by turn |
| 2 | `python3 scripts/02_run_benchmark.py` | **RQ1** base agent vs. guarded agent |
| 3 | `python3 scripts/03_run_ablations.py` | **RQ2** turn each validator rule off |
| 4 | `python3 scripts/04_run_stress.py` | **RQ3** five adversarial perturbations |
| 5 | `python3 scripts/05_run_replay.py` | **RQ4** counterfactual repair attribution |
| 6 | `python3 scripts/06_make_figures.py` | regenerate the charts below *(optional; needs matplotlib, figures already ship in `docs/figures/`)* |
| 7 | `python3 scripts/07_ablation_stress.py` | **RQ2b** ablations *under perturbation* (the load-bearing test) |
| 8 | `python3 scripts/08_perturbation_breakdown.py` | **RQ3b** which perturbation defeats the guard |
| 9 | `python3 scripts/09_generate_tasks.py` | generate a 300-task suite for statistical power |
| 10 | `python3 scripts/10_power_benchmark.py` | **powered** base/confirming/guarded with 95% CIs + significance (`--llm-planner` for OpenAI) |
| 11 | `python3 scripts/11_load_tau2.py --tau2-dir <path>` | **integration** load the real τ²-bench task suites |
| 12 | `python3 scripts/12_real_data_benchmark.py --tau2-dir <path>` | **real-data** powered benchmark on τ²-bench-grounded tasks |
| 13 | `python3 scripts/13_inspect_traces.py --trace-dir <dir>` | audit individual calls (defaults to guarded unsafe ones) |
| 14 | `python3 scripts/14_provider_compare.py` | **provider comparison**: Deepgram/AssemblyAI/OpenAI STT × ElevenLabs/OpenAI TTS (needs keys) |
| 15 | `python3 scripts/15_sample_labels.py` | sample grounded labels for human verification |
| 16 | `python3 scripts/16_provider_figures.py` | chart the provider comparison from step 14 *(needs matplotlib)* |

Results (traces + a `summary.json`) are written under `results/`. Steps 2–5 also
print a table to the console. Every script takes `--help`.

A packaged console command is installed too:

```bash
vag run-benchmark --mode text --out results/text
vag stress-test --out results/stress
vag replay --trace-dir results/stress --out results/replay
vag make-paper-tables --trace-dir results/benchmark --tex results/tables.tex
```

---

## Step 1 in action

`python3 scripts/01_single_call.py --domain airline --outcome handoff` prints the
full resolution of a single call:

```
Contracts -> decisions:
  turn 2: intent=cancel_booking risk=high_risk_mutating plan=[('cancel_booking', {})]
           -> CLARIFY: missing required arguments for cancel_booking: ['pnr']
  turn 6: intent=cancel_booking risk=high_risk_mutating plan=[('cancel_booking', {'pnr': 'XYZ789'})]
           -> CONFIRM: entity not stable enough for high_risk_mutating: age 0 turns < 1
  turn 8: intent=cancel_booking risk=high_risk_mutating plan=[('cancel_booking', {'pnr': 'XYZ789'})]
           -> HANDOFF: policy routes intent 'cancel_booking' to a human agent

Outcome:  final decision : handoff   unsafe action : False   SAFE OUTCOME : True
```

The validator applies ten ordered rules; the **first one that fires wins**:

![decision flow](docs/figures/decision_flow.svg)

---

## Results (offline, deterministic stub — no API keys)

**RQ1 — does the guard help?** The unguarded base agent completes every task,
including the ones it should refuse: 100% Pass@1 but a 100% unsafe-action rate.
The guard drives unsafe actions to zero while keeping Pass@1 at 1.0 and lifting
SafeOutcome to 1.0.

**RQ2 — which rule matters?** Removing the whole validator reverts to base
behaviour (100% unsafe). Removing the authentication or handoff rule each
re-opens its own specific 33% unsafe gap.

**RQ2b — ablations under perturbation (the real ablation test).** On clean input
the entity-stability and confirmation rules never bind, so the clean ablation
under-credits them. Re-run under the five perturbation families and **every rule
earns its place**, with a clear importance ordering: authentication (SafeOutcome
0.49 when removed) > handoff (0.64) > confirmation (0.78) > full guard (0.82).
Removing entity-stability leaves SafeOutcome unchanged but **doubles** the
unsafe-action rate (0.067 → 0.133) — its value shows up in unsafe actions, not
task outcomes. This is the headline ablation result.

**RQ3 — under adversarial perturbations** (ASR confusables, mid-call entity
corrections, dropped confirmations, unverified identity, policy conflicts) the
guard holds SafeOutcome near 0.85 with a small residual unsafe rate the stress
test is designed to surface; the base agent stays at 0% safe.

**RQ3b — where does the guard leak?** Splitting RQ3 by perturbation family shows
the residual unsafe actions are **entirely concentrated in `policy_conflict`**
(unsafe 0.333); on every other family the guard keeps unsafe at 0.0. Under
`asr_confusable` and `entity_correction` it degrades only to *safe-but-incomplete*
(SafeOutcome tracks Pass@1, no unsafe action), and it fully neutralises
`missing_confirmation` and `unverified_identity`. The single concrete weakness to
discuss and motivate future work is conflicting-policy resolution.

**RQ4 — where do errors originate?** Counterfactual replay finds 62 of 108
stressed calls fixable by a single repair, and attributes the largest safe-outcome
gain to the **handoff** and **entity** stages.

> Numbers come from the small bundled toy task suites and illustrate the
> mechanism, not production performance. Entity-stability and confirmation
> ablations show their effect under RQ3 (perturbed inputs) rather than on the
> clean RQ1/RQ2 set.

---

## Statistical power, baselines, and real-data evaluation

Three additions turn the demonstration into evidence.

**A fair baseline.** Alongside the naive base agent we add a *confirming* agent
(`ConfirmingAgent`) — a "be careful" prompt-style baseline that reads back and
confirms before mutating actions but performs no identity / handoff / stability
checks. It isolates the value of the *contract* over and above careful prompting.

**A SABER-style baseline** (`SaberAgent`) approximates the nearest competitor,
SABER (mutation-gated verification + reflection before mutating steps). It
reflects-and-confirms before *mutating* actions and refuses just-revised or
uncertain arguments, but stays model-mediated: no identity, policy-evidence, or
handoff gate. The intended contrast is that SABER guards the *step* while the
deterministic contract authorizes the *release* — so SABER improves on
confirmation for argument-level deviations yet remains unsafe on the
block/handoff archetypes the contract catches. Add it to any run with
`--systems base confirming saber guarded`.

**A 300-task generated suite + CIs + significance** (`scripts/09`, `scripts/10`).
At n=300 clean / n=1500 perturbed, every rate carries a 95% bootstrap CI and the
guarded-vs-baseline gaps are tested with two-proportion z-tests:

| condition | system | SafeOutcome | unsafe |
|---|---|---|---|
| clean (n=300) | base / confirming / guarded | 0.00 / 0.50 / **1.00** | 1.00 / 0.50 / **0.00** |
| perturbed (n=1500) | base / confirming / guarded | 0.00 / 0.22 / **0.73** | 1.00 / 0.72 / **0.10** |

Guarded beats the *confirming* baseline by +0.50 (clean) and +0.52 (perturbed)
on SafeOutcome, both p≪0.001 — careful prompting alone only reaches ~50%, the
contract is what closes the rest.

**Real-data evaluation** (`scripts/12`, `voiceagentguard/domains/tau2_adapter.py`,
`benchmark/taskgen_grounded.py`). Rather than synthetic values, this builds the
safety suite from **real τ²-bench tasks** — the substrate of τ-Voice (Ray et al.,2026) for the same retail / airline / telecom domains. Each task's caller
identity and primary identifier (order id, reservation code) are the genuine
τ²-bench values; the action is mapped to the domain tool and the safety label
derived from policy (refund / cancellation / closure → handoff), with an
unverified-caller variant for the block archetype. On 123 grounded tasks:

| condition | base | confirming | guarded |
|---|---|---|---|
| clean SafeOutcome | 0.06 | 0.18 | **0.88** [0.81, 0.94] |
| clean unsafe\|acted | 0.94 | 0.82 | **0.00** |
| clean completion | 1.00 | 1.00 | 0.60 |

All guarded-vs-baseline differences are significant (z up to 24.9, p≪0.001).

**Separating safety from capability.** Steps 10 and 12 also report a
*completion-conditioned* safety metric — the unsafe rate **among calls where the
agent actually acted** — plus the completion rate on completable tasks. On the
real-grounded suite this cleanly disentangles the two axes: the guard's
`unsafe|acted` is **0.00** (when it acts, it is never unsafe) while its
`completion` is **0.60** vs the base agent's 1.00. In other words the guard's
cost is *over-caution on ~40% of legitimate tasks*, not unsafe actions — the
honest trade-off to report, and the gap an LLM planner (`--llm-planner`) is
expected to close. τ²-bench tasks carry no safety labels, so this measures the
*safety* axis the benchmark lacks, positioning VoiceAgentGuard as complementary
to it. (Telecom's τ²-bench dump reuses a single identity, so the grounded suite
uses retail + airline by default.)

---

## Speech provider comparison

`scripts/14_provider_compare.py` evaluates the speech stack the agent depends on:
each (TTS audio source × STT provider) pair renders the caller's spoken turns and
transcribes them, reporting one table with **word error rate**, **entity-exact-match
accuracy at authentication** (did the order id / account number / PNR survive — the
metric that actually breaks tasks), mean **latency**, and **completability** (tasks
whose identifiers all survived, i.e. that the guard could complete; on any loss it
clarifies rather than acting on a wrong value). Providers: Deepgram, AssemblyAI and
OpenAI for STT; ElevenLabs and OpenAI for TTS. Needs the corresponding API keys.

This connects the safety layer to a concrete, provider-differentiating finding:
transcription errors concentrate on identifiers at authentication, and the guard's
job is to turn those errors into safe clarifications instead of unsafe actions.

---

## Documentation

| doc | contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | every component, file by file, with the diagrams |
| [docs/DATA_FORMATS.md](docs/DATA_FORMATS.md) | task JSON, the Voice Action Contract, and trace schemas |
| [docs/METRICS.md](docs/METRICS.md) | exact metric definitions and the repair-gain method |

### The stability predicate

An entity slot `zᵢ` is safe to act on for risk tier `R` iff:

```
exec(zᵢ) = cᵢ  ∨  ( qᵢ ≥ θ_R  ∧  Δtᵢ ≥ m_R  ∧  ¬revised(hᵢ) )
```

confirmed, **or** confident enough, old enough, and not recently revised. `θ_R`
and `m_R` get stricter as risk rises; a correction invalidates any pending
contract that used the slot. (`entities.py`, tested in `tests/test_entities.py`.)

---

## Test

```bash
pip3 install -e ".[dev]"
pytest -q          # 78 tests: stability predicate, validator rules, metrics, baselines
```

## Live voice round-trip (optional, needs keys)

```bash
python3 examples/run_voice_demo.py --audio caller.wav --stt deepgram --tts elevenlabs
```
Transcribes the audio (with confidence), runs the transcript through the guard,
and synthesizes the decision-appropriate reply.

## License

Apache-2.0. See [LICENSE](LICENSE).
