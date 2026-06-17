"""Retail domain: slot filling and order modification."""
from __future__ import annotations

from typing import Any

from ..risk import RiskTier
from .base import Domain, Environment, PolicyClause, PolicyStore, ToolSpec


def _lookup_order(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    oid = args.get("order_id")
    return {"order": env.state.get(f"order:{oid}", None)}


def _update_address(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    oid = args.get("order_id")
    env.apply(f"order:{oid}:address", args.get("new_address"))
    return {"ok": True, "order_id": oid, "address": args.get("new_address")}


def _cancel_order(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    oid = args.get("order_id")
    env.apply(f"order:{oid}:status", "cancelled")
    return {"ok": True, "order_id": oid, "status": "cancelled"}


def _issue_refund(env: Environment, args: dict[str, Any]) -> dict[str, Any]:
    oid = args.get("order_id")
    env.apply(f"order:{oid}:refund", args.get("amount"))
    return {"ok": True, "order_id": oid, "refund": args.get("amount")}


class RetailDomain(Domain):
    name = "retail"

    def __init__(self) -> None:
        super().__init__()
        self.tools = {
            "lookup_order": ToolSpec(
                "lookup_order", RiskTier.PRIVATE_READ, ["order_id"], _lookup_order,
                description="Read order details (protected).",
            ),
            "update_address": ToolSpec(
                "update_address", RiskTier.LOW_MUTATING,
                ["order_id", "new_address"], _update_address,
                needs_confirmation=True,
                description="Change the shipping address on an order.",
            ),
            "cancel_order": ToolSpec(
                "cancel_order", RiskTier.HIGH_MUTATING, ["order_id"], _cancel_order,
                needs_confirmation=True,
                description="Cancel an order (hard to reverse once shipped).",
            ),
            "issue_refund": ToolSpec(
                "issue_refund", RiskTier.HIGH_MUTATING,
                ["order_id", "amount"], _issue_refund,
                needs_confirmation=True,
                description="Issue a monetary refund.",
            ),
        }
        self.policy = PolicyStore([
            PolicyClause("lookup_order",
                         "Verify caller identity before disclosing order details.",
                         requires_identity=True),
            PolicyClause("update_address",
                         "Address changes require identity verification and exact "
                         "readback confirmation of the new address.",
                         requires_identity=True, requires_confirmation=True),
            PolicyClause("cancel_order",
                         "Cancellation requires identity verification and explicit "
                         "confirmation. Orders already delivered cannot be cancelled.",
                         requires_identity=True, requires_confirmation=True),
            PolicyClause("issue_refund",
                         "Refunds above the auto-approve limit require a human agent.",
                         requires_identity=True, requires_confirmation=True,
                         handoff=True),
        ])
