# Retail domain policy

- **lookup_order** (private read): verify caller identity before disclosing order details.
- **update_address** (low-risk mutating): requires identity verification AND exact readback confirmation of the new address.
- **cancel_order** (high-risk mutating): requires identity verification and explicit confirmation. Delivered orders cannot be cancelled.
- **issue_refund** (high-risk mutating): refunds above the auto-approve limit require a human agent (handoff).
