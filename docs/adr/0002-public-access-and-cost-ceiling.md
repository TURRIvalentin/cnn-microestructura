# ADR 0002 — Public access, abuse limits and cost ceiling

- **Status:** accepted (2026-12-20)
- **Phase:** 5
- **Deciders:** project owner

## Context

The service will be reachable from the internet. Owner decisions (2026-12-20): the public web
demo uses **no key** but strict per-IP limits and low concurrency; API keys are for
programmatic use; `/health` is public; minimum 0 and maximum 2 replicas; a monthly budget
with alerts (amount and e-mail passed at deploy time, never committed).

## Decision

### Two entry points

| | `POST /predict` (programmatic) | `POST /demo/predict` (web demo) |
|---|---|---|
| Authentication | `X-API-Key` header, required | none |
| Rate limit | 60 requests/min per key | 5 requests/min and 50/day per client IP; 60/min in total for all IPs |
| Concurrency | shared pool of 2 predictions per replica; wait at most 5 s, then 503 | 1 prediction per replica, no queue: busy → 429 |
| Body limit | 10 MB | 5 MB |
| CORS | not allowed from browsers | only the demo page's origin |

Common to both:

- **Keys.** `API_KEYS` holds one or two keys (two allow rotation without downtime), each at
  least 32 random bytes, stored in Key Vault. They are compared in constant time on their
  SHA-256 digests. With no keys configured, `/predict` rejects every request (secure default).
- **Timeouts.** Reading the body: 15 s (408), against slow-body attacks. Prediction: 10 s
  (504); the concurrency slot is released only when the computation actually ends, so
  timeouts cannot oversubscribe the CPU. Keep-alive: 5 s. At most 8 open connections per
  replica (`--limit-concurrency`); beyond that uvicorn answers 503.
- **Client IP.** Taken from `X-Forwarded-For`, counting `FORWARDED_HOPS` entries from the
  right (1 behind the Container Apps ingress), never from the left-most entry, which the
  client controls. The rate-limit table is bounded (least-recently-used eviction) so that many
  distinct IPs cannot exhaust memory.
- **Headers.** 429 and 503 carry `Retry-After`. `/docs` and `/openapi.json` are disabled in
  production (`DOCS_ENABLED=false`).
- **Kill switch.** `scripts/azure/kill_switch.sh` disables the ingress (stops all traffic and
  billing for requests within minutes). It is run by the owner.

All values above are fixed here before deployment and documented in `docs/API.md`.

### Cost ceiling

Prices from the Azure Retail Prices API, `eastus2`, consumption, retrieved 2026-12-20
(USD; to be re-checked with the pricing calculator before the first deploy):

| meter | price |
|---|---|
| Container Apps vCPU, active | 0.000024 per vCPU-second |
| Container Apps memory, active | 0.000003 per GiB-second |
| Container Apps requests | 0.40 per million (first 2 million per month free) |
| Container Apps free grant | 180,000 vCPU-s and 360,000 GiB-s per subscription per month |
| Container Registry Basic | 0.1666 per day |
| Log Analytics ingestion | first 5 GB per month free, then 2.76 per GB |
| Key Vault operations | 0.03 per 10,000 |

- **Expected (demo traffic):** registry about **5.1/month**; Container Apps within the free
  grant (each wake-up is about 5 min at 0.5 vCPU, so ~0.4 % of the grant); Log Analytics
  under the free 5 GB with a 0.15 GB daily cap; Key Vault and storage cents.
  **About USD 5–6 per month.**
- **Ceiling from the replica limit:** two replicas of 0.5 vCPU / 1 GiB active 24 h a day
  cost 2 × (0.5 × 0.000024 + 1 × 0.000003) × 2,628,000 s ≈ **78.8/month**, or **≈ 73.4**
  after the free grant, plus the registry: **≈ USD 79/month** for compute and registry. This
  is a ceiling on compute, not on the bill.
- **What the replica limit does not cap: requests.** Every HTTP request that reaches the
  ingress is billable, including those the app rejects with 401/429. A flood of 100
  requests/s would mean about 259 million requests a month, ≈ USD 103 on top of the compute
  ceiling. In-app limits protect the CPU and the model, not the request bill. Mitigations:
  the budget alerts, an Azure Monitor alert on the request count (more than 50,000 requests
  in a day), and the kill switch.
- **Open item, to verify before deploying:** the Retail Prices API lists a new Container Apps
  meter "Environment Management Hour" (0.10/hour ≈ 73/month, effective 2026-09-01). The
  official pricing and billing pages (last updated March 2026) describe a management charge
  only for Dedicated workload profiles, private endpoints and planned maintenance, none of
  which this design uses. If the pricing calculator shows that meter for a Consumption-only
  environment, the expected cost becomes ≈ USD 78/month and the design must be revisited with
  the owner before deploying.

### The budget warns; it does not stop spending

An Azure budget only sends notifications when actual or forecast spend crosses a threshold;
it **does not stop, scale down or delete** any resource, and cost data can lag by up to a day
or more. Stopping spend requires an action: the kill switch, scaling to zero replicas, or
deleting the resource group.

## Consequences

- The demo can be abused within the limits above. The worst case is bounded for compute
  (≈ USD 79/month) but not for request charges, which rely on alerts and a manual kill switch.
- A shared office or carrier NAT shares one IP and therefore one demo quota.
- Limits are per replica: with 2 replicas the effective limits are up to twice those
  configured.
