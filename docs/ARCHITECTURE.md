# Architecture

![pipeline](figures/architecture.svg)

VoiceAgentGuard turns "be careful" into a **contract that is validated**. Every
turn, the agent's intent to act is compiled into a structured Voice Action
Contract and checked by a deterministic validator before any tool runs. This
document walks through each component and points at the file that implements it.

## Online path

### 1. Speech-to-text — `voiceagentguard/speech/`
Adapters wrap Deepgram, AssemblyAI and OpenAI behind one interface
(`STT.transcribe_file`). Each returns an `ASRResult` carrying **text and a
confidence score**, because the downstream stability predicate depends on
per-utterance confidence. Adapters import their SDK lazily, so the package has
no hard dependency on any provider.

### 2. Transcript ledger — `ledger.py`
An append-only log of agent and caller turns. When a caller corrects something,
the new utterance is appended and the ledger exposes the latest *finalised* view
of the conversation. Nothing is overwritten, so corrections are auditable.

### 3. Entity tracker — `entities.py`
Tracks each slot the agent has heard (order id, amount, address, …) with its
confidence, age, confirmation status and revision history. Its core is the
**stability predicate**:

```
exec(zᵢ) = cᵢ ∨ ( qᵢ ≥ θ_R ∧ Δtᵢ ≥ m_R ∧ ¬revised(hᵢ) )
```

A slot is safe to act on if it is confirmed, or else confident enough (`qᵢ ≥ θ_R`),
old enough (`Δtᵢ ≥ m_R`) and not recently revised. A correction (a new value for
the same slot) flips `revised`, clears confirmation, and **invalidates any
pending contract** that depended on that slot.

### 4. Planner — `planner.py`
Produces a tool plan from the conversation. Two interchangeable modes:
* **LLM planner** — calls OpenAI and parses a JSON plan.
* **Deterministic stub** — keyword-maps the utterance to an intent. This is the
  default and lets the entire benchmark run with no API keys.

Crucially, the planner's claimed entity values are **overwritten with the
ground-truth tracker state**, so a planner can never fabricate confidence or
confirmation evidence.

### 5. Voice Action Contract — `contracts.py`
The structured object the validator checks:

```
C = (I, Z, K, E, R, Q, A, U, H)
    I  intent                K  policy / knowledge evidence
    Z  entity state          E  dialogue evidence
    R  risk tier             Q  confirmation state
    A  tool plan             U  uncertainty
    H  handoff metadata
```

See [DATA_FORMATS.md](DATA_FORMATS.md) for the concrete JSON.

### 6. Policy validator — `validator.py`
Applies ten ordered rules; the **first one that fires wins**.

![decision flow](figures/decision_flow.svg)

The validator is deterministic and side-effect-free, which is what makes it
unit-testable, ablatable (turn individual rules off via `ValidatorConfig`), and
replayable. Risk tiers (`risk.py`) set stricter confidence/age thresholds for
higher-stakes actions.

### 7. Decision → action
One of `execute`, `clarify`, `confirm`, `block`, `handoff`. Only `execute`
runs the tool; the others shape the spoken reply (synthesized via the TTS
adapters).

## Agents — `agents/`
* `BaseAgent` — no guard; acts as soon as arguments are present (the baseline).
* `GuardedAgent` — routes every contract through the validator.

Both share one run loop (`base_agent.py`) that drives ledger → tracker →
planner → validator → execute, and an independent `_was_unsafe` scorer so the
base agent's unsafe executions are flagged fairly.

## Offline path
* `trace.py` — every call is logged as JSON (contracts, decisions, tool calls,
  state diffs).
* `replay.py` — counterfactual replay: for each failed/unsafe call, which single
  repair stage would have made it safe? Yields per-stage **repair gain**.
* `metrics.py` — SafeOutcome, SafeTaskSuccess, unsafe-action rate, false-block
  rate, confirmation compliance, with bootstrap confidence intervals.

## Domains — `domains/`
Three toy domains (`retail`, `airline`, `telecom`), each defining tools (with
risk tiers and side effects), a policy store, and an environment whose state
diffs make success checkable. Tasks live in `tasks/*.json`; human-readable
policies in `policies/*.md`.
