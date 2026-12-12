# Meridian Cloud — Product Pricing, SLAs & Security

Product documentation v3.2, updated February 2026.

## Plans & SLA Comparison

| Plan | Price per User | Data Retention | Uptime SLA | Support Response Target | API Rate Limit |
|---|---|---|---|---|---|
| Starter | USD 0 / month (up to 5 users) | 30 days | 99.5% | 72 hours (forum) | 120 req/min |
| Team | USD 18 / user / month | Unlimited | 99.9% | 8 business hours (email) | 1,000 req/min |
| Enterprise | Custom annual contract | Unlimited + custom retention | 99.99% | 1 hour (24/7 dedicated Slack) | 10,000 req/min |

Annual billing saves **20%** on Team plans. Verified nonprofits receive a **50% discount** on Team seats.

## Security & Compliance

Meridian Cloud is **SOC 2 Type II** and **ISO 27001** certified.
All customer data is encrypted with **AES-256** at rest and **TLS 1.3** in transit.
Automated backups run every 6 hours with 30-day point-in-time recovery.
We never train foundation models on customer workspace data. External penetration tests run quarterly.

## Data Export & Deletion

Workspace admins can export all data in JSON or Parquet format from Settings > Data Export.
Exports complete within 24 hours for workspaces under 100 GB.
Deleting a workspace triggers a **30-day grace period** before permanent cryptographic erasure.
