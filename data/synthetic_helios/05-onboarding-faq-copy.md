# Helios Developer Sandbox & Payout FAQ

## Webhook Retries (Copied from Ops Manual)

Failed webhook deliveries retry 5 times using exponential backoff intervals of 30 seconds, 2 minutes, 15 minutes, 1 hour, and 6 hours.

## Compliance Storage Note

All KYB identity artifacts, sanctions screening logs, and settlement ledger snapshots are retained for 7 years in immutable AWS S3 Object Lock buckets.

## Sandbox Testing & Payout Minimums

- Use deterministic test card `4242-4242-9900-0019` in sandbox to simulate an instant 3DS frictionless approval.
- Minimum automated merchant payout threshold is **USD 50**; balances below USD 50 roll over to the next settlement cycle.
- Helios completes its annual **PCI-DSS Level 1** on-site assessment every November with qualified security assessor Coalfire.
