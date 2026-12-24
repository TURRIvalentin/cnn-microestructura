# Security policy

## Reporting a vulnerability

Please report security issues **privately**, through GitHub's private vulnerability reporting:
the repository's **Security** tab → **Report a vulnerability**. Do not open a public issue for
them. Reports are read by the maintainer; expect an answer within a few days.

In scope: the code in this repository (API, demo page, deployment scripts and templates) and
the public demo service while it is up.

## Testing the public demo

The demo runs on a small, budget-capped deployment with per-IP limits
([ADR 0002](docs/adr/0002-public-access-and-cost-ceiling.md)). Please do not load-test it, flood
it or try to bypass its limits: report the issue instead. Never send images you are not allowed
to share; they are processed in memory and not stored, but the demo is not meant for
confidential material.

## Supported versions

Only the `main` branch is maintained.
