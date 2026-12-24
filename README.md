# PawSpark — one photo, a second chance

**Live demo:** https://lexlee-ai.github.io/pawspark/  
**Demo video:** [2:55 walkthrough](video/pawspark-demo.mp4)  
**Kaggle competition:** [PetFinder.my — AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
**Track:** main + Budget Deployment Award (near-zero inference/hosting cost, browser ONNX, static hosting)

PawSpark is a real, usable digital fundraising product for pet rescues — not a leaderboard score. A person uploads a rescue pet's photo; a **real vision model runs entirely in their browser**; the result becomes a photo-coaching report, a shareable **Pet Card**, and an optional **PawPledge** for the shelter. Rescues can also run a compact Adoption Speed model to decide which long-stay pet should get the next spotlight.

The whole product is a static site: no backend, no API keys, no per-photo inference bill, no image upload endpoint. All money movements are **simulated** in this demo; the production hook is documented and obvious.

---

## What is actually implemented

| Flow | What works in the live demo | Model / logic |
|---|---|---|
| **Photo Studio** | Upload JPG/PNG/WebP (≤12 MB) or pick a real PawPularity sample; get an estimated score, a typical-error band, a 12-flag photo audit, and the top 3 things to try next | Frozen **DeIT-Tiny** CLS embedding → ridge score head; a 2-layer MLP flag head; both exported to one 22.6 MB ONNX graph and run with ONNX Runtime Web (WASM, 1 thread, no COOP/COEP) |
| **Pet Card** | Live editable pet name + shelter; score, message and pledge update; **Download card PNG** (1080×1350 canvas export); **Copy challenge link** with `?pet=&score=&shelter=&rate=` | Client only |
| **PawPledge** | Choose $0.10 / $0.25 / $0.50 per point (capped at $50); see exact shelter share (90%) and estimated processing (10%); demo checkout; local ledger and receipt | Simulated payment; production path = Stripe Payment Links + webhook, idempotency key, receipt email |
| **Forever Card** | Optional $4.99 premium card; 80% shelter / 10% platform / 10% payment; unlocks per photo; demo checkout | Simulated payment |
| **Shelter Triage** | Fill a pet profile or load the urgent sample; get predicted Adoption Speed class, all 5 probabilities, long-stay risk (P[91+ days]), expected days, and 3 next actions | Browser **MLP (49 features)** in ONNX; logistic fallback in JSON; offline HGB + text SVD baselines reported on the page |
| **Impact** | Live demo ledger from localStorage; monthly active-user slider (100–20,000) with hosting/inference cost, expected rescue funds, and cost/funds ratio | Transparent assumptions; see [docs/cost-model.md](docs/cost-model.md) |
| **Trust & safety** | 12 MB/type/pixel guards, SHA-256 duplicate-photo pledge block, hidden honeypot, 1.5 s dwell-time check, 12 payments/hour browser limit, text escaping, no live PetFinder scraping | Production hardening path documented on page and in [docs/architecture.md](docs/architecture.md) |

---

## Real measurements (not cherry-picked)

All numbers are 5-fold cross-validation on the official datasets. Full model card: [docs/model-card.md](docs/model-card.md).

### PawPularity (n = 9,912; target 0–100)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Constant training mean (baseline) | 20.591 | 15.426 | 0.000 |
| Frozen DeIT-Tiny embedding → Ridge, α=1000 | **18.711** | **13.870** | **0.174** |
| Embedding + 12 ground-truth flags → Ridge, α=1000 | 18.709 | 13.867 | 0.174 |
| Browser model (embedding-only head + flag MLP) | 18.711 | 13.870 | 0.174 |

The +flags gain is 0.0018 RMSE — noise-level. We therefore ship the simpler embedding-only score head and use flags only as a soft photo audit. The model shrinks toward the mean: true 0–19 photos are over-predicted by +23.4 avg; true 80–100 photos under-predicted by −44.8; RMSE is 10–12 in the middle and 26–46 at the tails. **The UI says this out loud.**

### 12 photo flags (multi-label MLP head)

- Macro AUC **0.845** across the 12 flags.
- Strong: Collage 0.970, Human 0.938, Occlusion 0.927, Info 0.927, Near 0.921, Group 0.877.
- Middle: Subject Focus 0.857, Face 0.842, Accessory 0.824, Eyes 0.782, Blur 0.727.
- Weak: **Action 0.544** (near random). F1 at 0.5 is 0.0 for rare positives (Subject Focus, Action); this is why flags are presented as probabilities/hints, never as facts.

### Adoption Speed (n = 14,993; 5 classes)

| Model | Accuracy | Macro-F1 | QWK |
|---|---:|---:|---:|
| Majority class | 0.280 | 0.088 | 0.000 |
| Offline HGB, tabular only | 0.433 | 0.344 | 0.372 |
| Offline HGB, tabular + TF-IDF→SVD(128) | **0.442** | **0.356** | **0.388** |
| Browser MLP (49 features), 5-fold | 0.386 | 0.291 | 0.287 |
| Logistic fallback (49 features) | 0.357 | 0.263 | 0.222 |

The browser MLP is a deployable compromise, not the best model. Offline class-0 recall is only 4.6% — the model almost never says “within 7 days”. The product therefore shows **all five probabilities + long-stay risk** for triage, not a single hard verdict.

---

## Reproduce locally

No build step, no Node required to view:

```bash
git clone https://github.com/LexLee-AI/pawspark.git
cd pawspark
python3 -m http.server 8000
# open http://localhost:8000
```

The first photo analysis downloads ~22.6 MB of ONNX model + ~15 MB ORT WASM, then the browser caches them. After that it is offline-capable except for fonts (none external — system fonts only).

- Kaggle notebook (public, end-to-end): [`notebook/pawspark_kaggle.ipynb`](notebook/pawspark_kaggle.ipynb) — link on Kaggle: see [docs/writeup.md](docs/writeup.md).
- Model export script: `scripts/export_petnet.py` (reproduces `assets/model/pawspark_petnet.onnx` from the saved embeddings + flag head).
- Training/eval scripts used: `scripts/train_pawpularity.py`, `scripts/train_adoption.py`, `scripts/train_flag_head.py`, `scripts/train_adoption_mlp.py`.

### Data

Official Kaggle competition data only: PetFinder.my Adoption Prediction (14,993 train profiles, descriptions, images) and PawPularity (9,912 train + 8 test photos). **No live PetFinder.my scraping.** The four sample photos are from the public PawPularity train split and are used only to demo the product. Original dataset rights remain with PetFinder.my / Kaggle.

Backbone: `facebook/deit-tiny-distilled-patch16-224` (Apache-2.0, via Hugging Face Transformers), frozen; only linear/MLP heads are trained. ONNX Runtime Web 1.31.1 (MIT).

---

## Rubric alignment

| Criterion (weight) | What PawSpark does |
|---|---|
| **Data Science & Modeling (30%)** | Two official tasks; five-fold CV; constant/majority baselines; alpha sweep; per-band error analysis; per-flag AUC; honest failure cases (Action 0.54, class-0 recall 4.6%, tail RMSE 46) |
| **Impact & Viability (30%)** | 90% of pledges and 80% of Forever Card go to a chosen rescue; $0 platform fee on pledges; local pet-business sponsor match; transparent unit economics ~$226 funds per 1,000 MAU against $0.10 hosting; no real-money claims |
| **Functionality & UX (20%)** | Upload → score → audit → card → pledge in one page; real downloads; copyable challenge link; shelter triage form; responsive layout; error/loading/empty states; accessible labels, `aria-live`, skip link |
| **Operating Cost & Margin (10%)** | Static GitHub Pages + browser WASM; zero server inference; zero per-photo marginal cost; 22.6 MB quantized? (no — fp32, tiny) model cached; calculator on page |
| **Writeup & Demo Video (10%)** | ≤1,500-word writeup; 3-minute captioned demo; public notebook + repo + live demo |

---

## Limits and what we would do next

- **Individual scores are uncertain (±18.7 RMSE).** We show a range and training median, never a single “truth”.
- **Adoption Speed is a triage aid**, trained on Malaysian 2019–2021 listings; class 0 and rare profiles are poorly predicted.
- **Payments are simulated.** Real deployment needs Stripe Connect/verified rescue onboarding, KYC, refunds, a server-side ledger, rate limiting at the edge and signed webhooks.
- **Flag head is weak for Action/Blur.** A larger fine-tuned backbone or human-in-the-loop labels would help; for now we use soft hints and never block or shame a pet.
- **No photo storage / no live scraping.** Uploads stay in the tab; card links intentionally omit the image.
- **Next:** quantize the vision backbone to int8 (~6 MB), add WebGPU with WASM fallback, add real Stripe Payment Links + Turnstile, and run a small pilot with one shelter to measure conversion honestly.

## Repo layout

```
pawspark/
├── index.html                 # single-page product
├── assets/
│   ├── app.js                 # all client logic (ORT, UI, checkout, triage, canvas export)
│   ├── style.css
│   ├── model/                 # ONNX models + schemas + metadata
│   ├── vendor/                # ORT WASM runtime (self-hosted, no CDN)
│   └── samples/               # 4 real PawPularity trailer photos
├── notebook/pawspark_kaggle.ipynb
├── scripts/                   # reproducible training / export scripts
├── docs/                      # writeup, model card, cost model, architecture, demo script
└── README.md
```

## License

Code: MIT (see `LICENSE`). Model weights: derived from Apache-2.0 DeIT-Tiny checkpoint; trained heads and app code released under MIT. Dataset and sample images remain under their original PetFinder.my / Kaggle terms and are excluded from the MIT grant.