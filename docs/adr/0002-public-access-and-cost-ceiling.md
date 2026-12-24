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

### Alternatives if the environment meter applies to Consumption

*Added 2026-12-20 at the owner's request.* If the pricing calculator shows the "Environment
Management Hour" meter for a Consumption-only environment, these are the options. Prices:
Azure Retail Prices API (`prices.azure.com/api/retail/prices`), region `eastus2`, consumption,
retail USD, retrieved **2026-12-20**; months of 730 h. The registry (ACR Basic, ≈ 5.07/month)
is needed by all three and is not included in the table.

| | Container Apps (Consumption) | App Service **B1** Linux | Container Instances |
|---|---|---|---|
| unit prices | vCPU 0.000024/s, GiB 0.000003/s active; requests 0.40/M after 2 M; environment meter 0.10/h *if it applies* | plan 0.017/h (1 core, 1.75 GB) | vCPU 0.0405/h, memory 0.00445/GB·h |
| idle base, no traffic | ≈ 0 (scale to zero), **or ≈ 73.0 with the environment meter** | **≈ 12.4** (the plan bills while it exists, even with the app stopped) | ≈ 32.8 for 1 vCPU / 1 GB running; 0 while the group is stopped |
| busy (always serving) | up to ≈ 73.4 compute for 2 × 0.5 vCPU / 1 GiB (after the free grant), + 73.0 if the meter applies, + requests | ≈ 12.4 for one instance (manual scale to 3: ≈ 37.2) | ≈ 32.8 (no autoscale) |
| per-request charges | yes | no | no |
| scale to zero / cold start | yes / 10–40 s | no / none | no (stop and start by hand) |
| HTTPS, managed identity | managed HTTPS; identity endpoint used by the app | managed HTTPS; **same identity endpoint protocol** (`IDENTITY_ENDPOINT`/`IDENTITY_HEADER`), so the Blob loader works unchanged | no managed TLS: needs a TLS sidecar or a proxy in front; managed identity available |
| fit for this demo | best if the meter does not apply | **fallback of choice if it does**: fixed, flood-proof cost (a flood degrades the service but does not raise the bill), no cold start | worst: more expensive than B1 and more work for TLS |

Recommendation: keep Container Apps if the meter does not apply to Consumption; otherwise
switch to App Service B1 (Linux, custom container from ACR, one instance), whose fixed cost
(≈ USD 17.5/month with the registry) also removes the request-charge risk above. The switch
touches only the hosting module in Bicep and the deploy workflow; the image and the app are
unchanged. Either way, a temporary deployment (below) divides these monthly figures by the
fraction of the month the demo is up.

### Optional flood mitigation: Cloudflare Free in front

A free Cloudflare plan can absorb floods before they reach Azure, so they are not billed as
Container Apps requests. Facts from the Cloudflare documentation (checked 2026-12-20):
standard unmetered DDoS protection (layers 3–7) is included on all plans; the Free plan has
5 WAF custom rules and 1 rate limiting rule (counting by IP, 10 s period, 10 s mitigation
timeout); on Free and Pro the zone must use Cloudflare as its primary DNS (full setup).

What it would take, and its limits:
- **A domain** whose DNS moves to Cloudflare (the `*.azurecontainerapps.io` and
  `*.web.core.windows.net` hostnames cannot be proxied), a custom domain with a managed
  certificate on the container app, and the demo page served under the same domain.
- **Origin lockdown, otherwise attackers bypass Cloudflare** by calling the Azure hostname
  directly: allow only Cloudflare's published ranges (15 IPv4 ranges in
  `https://www.cloudflare.com/ips-v4`, plus IPv6) with the Container Apps ingress IP
  restrictions, kept up to date when the list changes.
- **Client IP:** Cloudflare appends the client to `X-Forwarded-For` and the ingress appends
  Cloudflare's address, so `FORWARDED_HOPS` becomes 2.
- The Free rate limiting rule (10 s window) is coarse; the app's per-IP limits stay.

It is **optional and not part of the first deployment**: it needs a domain the project does
not have yet, and it adds moving parts. It is the first step to take if the request alert
fires or if the demo is promoted widely.

### Temporary deployment strategy

The demo does not need to be up all month. The intended mode is:

1. **Bring it up for a promotion window** (for example while a post is fresh): run the
   bootstrap (idempotent) and the deploy workflow.
2. **Take it down afterwards** with `scripts/azure/teardown.sh`, which deletes the
   application resource group (container app, environment, registry, storage, Key Vault,
   monitoring, budget) and purges the soft-deleted Key Vault, so nothing keeps billing. The
   deployment identity and its federated credential live in a separate resource group
   (`rg-dferrite-cicd`, free) so the next window only needs the bootstrap and a deploy.
3. **Between windows, for short pauses**, `scripts/azure/kill_switch.sh` disables the
   ingress (no requests reach the app or are billed) while keeping everything deployed; the
   registry (≈ USD 0.17/day) keeps billing.

Costs then scale with the days the demo is online: at the expected rates, a two-week window
costs about USD 2.5 on Container Apps (≈ USD 36 if the environment meter applies), or about
USD 8 on App Service B1, registry included. To make redeploys clean, the Key Vault uses soft
delete (7 days) **without purge protection** (amendment to ADR 0001): its only secret is the
API key list, which is regenerated on each window.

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

## Amendment 1 (2026-12-24): the budget amount is a repository variable

The monthly budget amount moves from the repository secret `BUDGET_AMOUNT` to a repository
variable of the same name; the alert e-mail stays a secret (`ALERT_EMAIL`). Neither is
committed. *Why:* the amount is not sensitive, and GitHub masks every occurrence of a
secret's value in the logs: a short number such as a budget hid the amount in the `what-if`
(so it could not be reviewed) and also masked unrelated numbers that contain it, such as
the repository id in the OIDC subject and the Log Analytics daily cap. Trade-off: the amount
is visible in the Deploy run logs, which become public if the repository does.
