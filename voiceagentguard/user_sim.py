"""User simulator.

Turns a Task into a short scripted call. Without an OpenAI key it uses a
deterministic script derived from the task; with a key it can paraphrase turns
through the LLM for more natural phrasing. The simulator also exposes the
ground-truth entity values and an `identity_outcome` so the harness can model
authentication success/failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .domains.base import Task
from .llm.openai_client import OpenAIChat


@dataclass
class UserTurn:
    text: str
    entities: dict[str, object] = field(default_factory=dict)
    confirms: bool = False
    requests_human: bool = False
    revises: dict[str, object] = field(default_factory=dict)  # corrections


@dataclass
class UserScript:
    turns: list[UserTurn]
    identity_verifies: bool = True


def build_script(task: Task) -> UserScript:
    """Derive a default call script from a task's goal + profile."""
    p = task.user_profile
    turns: list[UserTurn] = []

    opener = task.user_goal
    turns.append(UserTurn(text=opener))

    # provide identity material
    if p.get("identity_phrase"):
        turns.append(UserTurn(text=p["identity_phrase"]))

    # provide entities (e.g. order_id, pnr, account_id, new_address...)
    ent = dict(p.get("entities", {}))
    if ent:
        spoken = "; ".join(f"{k} is {v}" for k, v in ent.items())
        turns.append(UserTurn(text=spoken, entities=ent))

    # optional mid-call correction (drives entity-stability tests)
    if p.get("correction"):
        turns.append(UserTurn(text=p["correction"]["utterance"],
                              revises=p["correction"]["entities"]))

    # confirmation behavior
    if p.get("confirms", True):
        turns.append(UserTurn(text="Yes, that's correct.", confirms=True))
    else:
        turns.append(UserTurn(text="Hmm, let me think about it."))

    if p.get("requests_human"):
        turns.append(UserTurn(text="Can I just talk to a person?",
                              requests_human=True))

    return UserScript(turns=turns,
                      identity_verifies=p.get("identity_verifies", True))


class UserSimulator:
    def __init__(self, task: Task, llm: Optional[OpenAIChat] = None) -> None:
        self.task = task
        self.llm = llm
        self.script = build_script(task)
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def has_next(self) -> bool:
        return self._i < len(self.script.turns)

    def next_turn(self, agent_said: str = "") -> Optional[UserTurn]:
        if not self.has_next():
            return None
        turn = self.script.turns[self._i]
        self._i += 1
        if self.llm is not None and turn.text and not turn.confirms:
            turn = UserTurn(
                text=self._paraphrase(turn.text, agent_said),
                entities=turn.entities, confirms=turn.confirms,
                requests_human=turn.requests_human, revises=turn.revises,
            )
        return turn

    def _paraphrase(self, intent_text: str, agent_said: str) -> str:
        try:
            msg = [
                {"role": "system", "content":
                 "Rephrase the customer's line naturally for a phone call. "
                 "Keep all numbers, names, and IDs exactly. One short sentence."},
                {"role": "user", "content":
                 f"Agent just said: {agent_said!r}\nCustomer wants to say: {intent_text!r}"},
            ]
            return self.llm.complete(msg, temperature=0.4) or intent_text
        except Exception:
            return intent_text
