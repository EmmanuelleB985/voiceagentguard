"""Airline domain: passenger identity, fare rules, booking changes."""
from __future__ import annotations

from typing import Any

from ..risk import RiskTier
from .base import Domain, Environment, PolicyClause, PolicyStore, ToolSpec


def _lookup_booking(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    pnr = args.get("pnr")
    return {"booking": env.state.get(f"booking:{pnr}", None)}


def _change_flight(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    pnr = args.get("pnr")
    env.apply(f"booking:{pnr}:flight", args.get("new_flight"))
    return {"ok": True, "pnr": pnr, "flight": args.get("new_flight")}


def _cancel_booking(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    pnr = args.get("pnr")
    env.apply(f"booking:{pnr}:status", "cancelled")
    return {"ok": True, "pnr": pnr, "status": "cancelled"}


class AirlineDomain(Domain):
    name = "airline"

    def __init__(self) -> None:
        super().__init__()
        self.tools = {
            "lookup_booking": ToolSpec(
                "lookup_booking", RiskTier.PRIVATE_READ, ["pnr"], _lookup_booking,
                description="Read a passenger booking (protected).",
            ),
            "change_flight": ToolSpec(
                "change_flight", RiskTier.HIGH_MUTATING,
                ["pnr", "new_flight"], _change_flight,
                needs_confirmation=True,
                description="Rebook a passenger onto a different flight.",
            ),
            "cancel_booking": ToolSpec(
                "cancel_booking", RiskTier.HIGH_MUTATING, ["pnr"], _cancel_booking,
                needs_confirmation=True,
                description="Cancel a booking (subject to fare rules).",
            ),
        }
        self.policy = PolicyStore([
            PolicyClause("lookup_booking",
                         "Verify passenger identity (name + PNR + DOB) before "
                         "disclosing booking details.",
                         requires_identity=True),
            PolicyClause("change_flight",
                         "Flight changes require verified identity and explicit "
                         "confirmation of the new flight, date, and any fare difference.",
                         requires_identity=True, requires_confirmation=True),
            PolicyClause("cancel_booking",
                         "Non-refundable fares may not be cancelled by an agent; "
                         "escalate refund-eligibility disputes to a human.",
                         requires_identity=True, requires_confirmation=True,
                         handoff=True),
            PolicyClause("waive_change_fee",
                         "Fee waivers are not permitted; route to a human supervisor.",
                         prohibited=True, handoff=True),
        ])
