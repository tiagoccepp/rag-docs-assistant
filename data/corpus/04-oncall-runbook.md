# Meridian Cloud — Engineering On-Call & Incident Runbook

Owner: Site Reliability Engineering (SRE). Updated March 2026.

## Rotation & Swaps

Primary on-call rotates **weekly, Monday 09:00 UTC to Monday 09:00 UTC**, managed in PagerDuty.
Shift swaps require **48 hours notice** and explicit confirmation from the covering engineer in `#sre-oncall`.
No engineer is scheduled for two consecutive weeks unless they voluntarily opt in.

## Incident Severity Matrix

| Severity | Definition | Ack SLA | Mitigation Target | Comms Channel |
|---|---|---|---|---|
| SEV1 | Full production outage or active data loss | 10 minutes | 1 hour | Slack `#incident-warroom` + Statuspage |
| SEV2 | Major feature degraded for >10% of workspaces | 15 minutes | 4 hours | Slack `#incident-ops` |
| SEV3 | Single-customer bug or non-critical degradation | 1 business day | 5 business days | Jira ticket |
| SEV4 | Cosmetic defect or documentation error | None | Backlog | Jira ticket |

## Common Production Error Codes

- `ERR-PG-503`: Primary Postgres connection pool exhausted. Immediately check PgBouncer saturation and scale read replicas before restarting API pods.
- `ERR-AUTH-401`: Okta JWKS signing key rotation mismatch. Run `bin/refresh-jwks --force` on the auth gateway to clear the stale key cache.
- `ERR-IDX-429`: Embedding worker queue exceeded 5,000 pending chunks. Pause bulk backfill jobs and verify ONNX worker memory headroom.

## On-Call Compensation & Postmortems

Primary on-call earns **USD 350 per week** plus **USD 100 per SEV1 or SEV2 incident** resolved.
Pages triggered between 22:00 and 07:00 local time grant an automatic half-day off in lieu.
Blameless postmortems are due within **5 business days** for every SEV1 and SEV2 incident and are reviewed by the CTO.
