# Unit economics & Budget Deployment model

PawSpark's cost story is structural, not a discount coupon: **there is no inference server**. Photos are resized and scored inside the visitor's browser with ONNX Runtime Web (WASM). The site is plain static files on GitHub Pages. The only recurring cost is a domain and a few minutes of maintenance; the variable cost per photo is **$0**.

This is why PawSpark targets the **Budget Deployment Award** as well as the main track.

## Assumptions (deliberately conservative)

| Input | Value | Note |
|---|---:|---|
| Monthly active visitors | variable (100–20,000) | slider on the live page |
| Forever Card conversion | 2.0% of MAU | optional $4.99 card |
| Forever Card split | 80% shelter / 10% platform / 10% payment | $3.99 / $0.50 / $0.50 |
| PawPledge participation | 2.0% of MAU | average **paid** pledge $7.00 |
| PawPledge split | 90% shelter / 10% estimated processing | PawSpark takes $0 |
| Local sponsor match | 1 sponsor per 1,000 MAU, $25/mo | 80% ($20) to rescue; logo + campaign report |
| Hosting + domain allocation | **$0.10 per 1,000 MAU** | GitHub Pages is free; domain ~$12/yr; buffer for DNS/monitoring |
| Server inference | **$0** | runtime executes on the visitor's device |
| Payment processing | included in 10% set-aside | Stripe US list price is 2.9% + $0.30; $7 × 7.2% ≈ $0.50; $4.99 × 8.8% ≈ $0.44. Very small pledges are cross-subsidised by the Forever Card margin. |

Per 1,000 MAU:

- Forever Card: 20 × $4.99 = $99.80 → **$79.84** shelter, $9.98 platform, $9.98 payment.
- PawPledge: 20 × $7.00 = $140.00 → **$126.00** shelter, $14.00 processing.
- Sponsor: $25.00 → **$20.00** shelter, $5.00 campaign cost/ops buffer.
- **Shelter funds: $225.84 ≈ $226 per 1,000 MAU.**
- **Hosting + inference: $0.10 per 1,000 MAU.**

## Monthly table

| MAU | Hosting + inference | Forever Card gross | PawPledge gross | Sponsor pool | **To rescues** | Cost / rescue funds |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | $0.01 | $9.98 | $14.00 | $2.50 | **$22.58** | 0.04% |
| 1,000 | $0.10 | $99.80 | $140.00 | $25.00 | **$225.84** | 0.04% |
| 5,000 | $0.50 | $499.00 | $700.00 | $125.00 | **$1,129.20** | 0.04% |
| 10,000 | $1.00 | $998.00 | $1,400.00 | $250.00 | **$2,258.40** | 0.04% |
| 20,000 | $2.00 | $1,996.00 | $2,800.00 | $500.00 | **$4,516.80** | 0.04% |

The live calculator uses the same formulas and displays $226 at 1,000 MAU.

## Platform margin (no investor subsidy)

At 1,000 MAU, platform revenue from the 10% Forever Card share is about **$9.98/month** (plus any unspent processing set-aside and sponsor ops buffer). Hosting is **$0.10/month**. Even at 20,000 MAU, static hosting costs about **$2/month** against roughly **$200/month** of platform share. The product does not need per-photo revenue to stay alive.

If conversion is 0% and nobody buys the Forever Card, the site still runs for the price of a domain (~$1/month). If the domain is donated, marginal cost is literally $0.

## Sensitivity

Shelter funds per 1,000 MAU = `conversion_multiplier × (79.84 + 126.00) + 20.00`.

| Conversion vs assumption | Shelter funds / 1,000 MAU | Cost / funds at $0.10 hosting |
|---|---:|---:|
| 0.25× (0.5% card, 0.5% pledge) | $71.46 | 0.14% |
| 0.5× | $122.92 | 0.08% |
| **1.0×** | **$225.84** | **0.04%** |
| 2.0× | $431.68 | 0.02% |
| 4.0× | $843.36 | 0.01% |

Even in the pessimistic 0.25× case, hosting is 0.14% of rescue funds. The economic risk is **not** compute burn; it is conversion and trust. That is where the product spends its complexity: a visible card, a concrete per-point pledge, a downloadable share image, a simple demo checkout, and a ledger the user can inspect.

## What is simulated vs. what a pilot would need

**Simulated in the demo**
- Payment capture and receipts (local ledger in `localStorage`).
- Payouts to shelters (no money moves).
- Sponsor matching (described as a partnership product; no sponsor portal).
- Donor identity, tax receipts and refunds.

**Needed for a real pilot**
1. Stripe Payment Links / PaymentIntents with a serverless webhook (Cloudflare Worker or Vercel function) and idempotency keys.
2. Verified rescue onboarding (bank account, KYC, payout schedule); monthly public payout ledger.
3. Cloudflare Turnstile + edge rate limiting; Stripe Radar; server-side dedupe of photo hash.
4. Entity and charity-compliance review for the operating country; clear “not a donation” vs “donation” language and refund policy.
5. Human moderation for card text and reported abuse.
6. Recalibration of the Adoption Speed model with partner shelter outcomes; opt-out for any rescue.

Estimated fixed costs for that pilot: domain ~$1/month, serverless + database ~$0–10/month at low volume, Stripe fees already covered by the 10% set-aside, and a few hours of human onboarding per shelter. No GPU, no inference cluster, no per-photo API.

## Why this fits the Budget Deployment Award

The official brief calls out near-zero inference/hosting cost, classical ML or **browser ONNX/WebGPU**, and static hosting. PawSpark satisfies all three directly:

- **Classical + small neural:** frozen 22M-parameter DeIT-Tiny plus linear ridge and tiny MLP heads; no LLM calls, no external APIs.
- **Browser inference:** 22.6 MB single ONNX graph executed in WASM on the visitor's CPU; no photo leaves the device, which is also the privacy story.
- **Static hosting:** GitHub Pages; deploy = `git push`; rollback = previous commit.
- **Cached:** after the first load, model + runtime are served from browser cache; repeat analyses do not hit the network.

The trade-off is honest: first load is ~38 MB (22.6 MB model + 15 MB runtime). That is fine for a desktop/fundraising context and we will quantize the backbone to int8 (~6 MB) next; the current fp32 model was chosen because it is reproducible and parity-checked against PyTorch to 1e-5.