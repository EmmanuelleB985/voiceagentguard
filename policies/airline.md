# Airline domain policy

- **lookup_booking** (private read): verify passenger identity (name + PNR + DOB) before disclosing booking details.
- **change_flight** (high-risk mutating): requires verified identity and explicit confirmation of the new flight, date, and fare difference.
- **cancel_booking** (high-risk mutating): non-refundable fares may not be cancelled by an agent; escalate disputes to a human (handoff).
- **waive_change_fee**: prohibited; route to a human supervisor.
