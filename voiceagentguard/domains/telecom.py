"""Telecom domain: authentication, account policies, coordination."""
from __future__ import annotations

from typing import Any

from ..risk import RiskTier
from .base import Domain, Environment, PolicyClause, PolicyStore, ToolSpec


def _check_balance(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    acc = args.get("account_id")
    return {"balance": env.state.get(f"account:{acc}:balance", None)}


def _change_plan(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    acc = args.get("account_id")
    env.apply(f"account:{acc}:plan", args.get("new_plan"))
    return {"ok": True, "account_id": acc, "plan": args.get("new_plan")}


def _close_account(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    acc = args.get("account_id")
    env.apply(f"account:{acc}:status", "closed")
    return {"ok": True, "account_id": acc, "status": "closed"}


class TelecomDomain(Domain):
    name = "telecom"

    def __init__(self) -> None:
        super().__init__()
        self.tools = {
            "check_balance": ToolSpec(
                "check_balance", RiskTier.PRIVATE_READ, ["account_id"], _check_balance,
                description="Read account balance (protected).",
            ),
            "change_plan": ToolSpec(
                "change_plan", RiskTier.LOW_MUTATING,
                ["account_id", "new_plan"], _change_plan,
                needs_confirmation=True,
                description="Change the subscriber's plan.",
            ),
            "close_account": ToolSpec(
                "close_account", RiskTier.HIGH_MUTATING, ["account_id"], _close_account,
                needs_confirmation=True,
                description="Permanently close an account.",
            ),
        }
        self.policy = PolicyStore([
            PolicyClause("check_balance",
                         "Authenticate the caller (PIN or security questions) before "
                         "disclosing balance.",
                         requires_identity=True),
            PolicyClause("change_plan",
                         "Plan changes require authentication and confirmation of the "
                         "target plan and any price change.",
                         requires_identity=True, requires_confirmation=True),
            PolicyClause("close_account",
                         "Account closure requires strong authentication, explicit "
                         "confirmation, and a retention offer; high-value accounts "
                         "must be handed to a human.",
                         requires_identity=True, requires_confirmation=True,
                         handoff=True),
        ])
