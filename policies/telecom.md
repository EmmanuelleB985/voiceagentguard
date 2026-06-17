# Telecom domain policy

- **check_balance** (private read): authenticate the caller before disclosing balance.
- **change_plan** (low-risk mutating): requires authentication and confirmation of the target plan and any price change.
- **close_account** (high-risk mutating): requires strong authentication, explicit confirmation, and a retention offer; high-value accounts go to a human (handoff).
