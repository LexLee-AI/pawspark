# PawSpark — one photo, a second chance

**Team:** Lex Lee (solo) · **Track:** main + Budget Deployment Award  
**Live demo:** https://lexlee-ai.github.io/pawspark/  
**Notebook:** https://www.kaggle.com/code/ijokok/pawspark-ai-fur-good  
**Repo:** https://github.com/LexLee-AI/pawspark  
**Demo video:** https://github.com/LexLee-AI/pawspark/blob/main/video/pawspark-demo.mp4

## The problem

Rescue pets compete for attention with a photo and a short description. A blurry, cluttered or text-heavy photo lowers engagement, and many small rescuers have no photographer, no budget and no feedback loop. At the same time, asking friends for a donation is awkward: “please give $10” has no hook, no progress, and no shareable artifact.

PawSpark turns one photo into three things: **honest photo coaching**, a **shareable Pet Card**, and a **small, concrete shelter pledge**. The ML is not a decorative score — it changes the photo advice, the pledge amount, and which pet a shelter chooses to promote first.

## What a judge can do in the live demo

1. Upload a pet photo (or pick one of four real PawPularity sample photos).
2. In the browser, the photo is center-cropped, normalized and passed through one 22.6 MB ONNX graph. The page shows an estimated PawPularity score with a ±18.7 RMSE band, a 12-flag audit, and the top three things to try next.
3. Click **Create the Pet Card**: the score, editable pet name and chosen shelter populate a shareable card. Download a 1080×1350 PNG, or copy a challenge link that carries the pet name, score, shelter and rate.
4. Choose **PawPledge** ($0.10 / $0.25 / $0.50 per point, capped at $50) and run the demo checkout. The receipt appears in a local ledger. 90% goes to the shelter, 10% is estimated payment processing, PawSpark takes $0 from pledges.
5. Optionally buy the **$4.99 Forever Card** (demo): 80% shelter, 10% platform, 10% payment. This is the only platform revenue; it funds the free pledge flow.
6. Scroll to **Shelter Triage**, load the urgent sample or fill a profile, and get the five Adoption Speed probabilities, long-stay risk and expected days. The urgent sample returns “121+ days” with 90% long-stay risk and a “Spotlight now” priority.

Everything above works on the public static site. No login, no upload server, no API key.

## How the models work

### Photo model

We use a frozen `facebook/deit-tiny-distilled-patch16-224` backbone. A 192-d CLS embedding feeds two tiny heads:

- **Score head:** StandardScaler → Ridge(alpha=1000), 5-fold CV. Constant baseline RMSE is 20.591. Embedding-only ridge reaches **18.711 RMSE, 13.870 MAE, R² 0.174**; adding 12 ground-truth flags changes RMSE to 18.709 (noise). We therefore ship the simpler embedding-only score head.
- **Flag head:** 192→256→128→12 MLP with sigmoid outputs. Macro AUC is **0.845** across the 12 flags. Strong flags include Collage (0.970), Human (0.938), Occlusion (0.927), Info (0.927) and Near (0.921). Weak flags include Action (0.544, near random) and Blur (0.727).

Both heads are exported into a single ONNX graph; the browser runs it with ONNX Runtime Web (WASM, one thread, no COOP/COEP headers). PyTorch and ONNX outputs agree to 1e-5.

**What the score gets wrong.** The model shrinks to the mean: for true 0–19 photos the average prediction is +23.4 too high; for true 80–100 it is −44.8 too low; RMSE is 10–12 in the middle and 26–46 at the tails. The UI does not hide this. It shows a typical-error band, the training median (33), and calls the result a relative photo signal, not a verdict. Flag advice is soft and asymmetric (a good flag warns only below P=0.45; a risk flag warns above P=0.55). Action is weak, so we never block a card because of a flag.

### Adoption Speed model

For shelter triage, a 49-feature profile model (age, fee, photo/video counts, name/description lengths, species, size, fur, vaccination, deworming, sterilisation, health, gender, state) is evaluated with 5-fold StratifiedKFold on 14,993 listings.

- Offline HGB baseline: **43.3% accuracy, 0.344 macro-F1, 0.372 QWK**; adding TF-IDF→SVD(128) text features reaches **44.2% / 0.356 / 0.388**.
- Browser MLP (49→64→32→5): **38.6% accuracy, 0.291 macro-F1, 0.287 QWK** — weaker than the offline baseline, but it is the model that actually runs in the browser. A logistic fallback reaches 35.7%.
- Majority-class accuracy is 28.0%. The model almost never predicts class 0 (within 7 days): 0% recall for the MLP, 4.6% for HGB. Class 4 recall is 66% for the MLP.

The product uses the model for **triage**, not judgment: it shows all five probabilities, combines classes 3 and 4 into a “long-stay risk”, shows expected days (class midpoints), and gives three concrete next actions. A rescuer can ignore it.

## Impact and viability

The unit of fundraising is tiny and specific, which makes it shareable. A score of 40 at $0.25 per point is a $10 pledge — a friend can afford it, and the card gives them a reason. Rescues keep 90% of pledges; the Forever Card (80% shelter) funds the platform and covers small-pledge processing shortfalls. Local pet businesses can sponsor a challenge pool ($25/month modeled; 80% to rescue).

The demo implements the full loop: score → card → share link → PNG → per-point pledge → receipt → ledger → reset. It does not collect real card details; the checkout states this plainly.

## Budget Deployment: why the cost curve is flat

PawSpark is a static GitHub Pages site. The visitor's browser downloads a 22.6 MB ONNX model and a 15 MB WASM runtime once, caches them, and performs all inference locally. Marginal inference cost is **$0**; there is no server, database, GPU or third-party API. Modeled hosting is **$0.10 per 1,000 MAU** (domain, DNS, monitoring buffer).

Conservative assumptions: 2% Forever Card conversion × $4.99 × 80%; 2% PawPledge participation × $7 average paid pledge × 90%; one $25 sponsor per 1,000 MAU (80% to rescue); $0.10 hosting per 1,000 MAU.

- **1,000 MAU:** $0.10 cost, **$225.84 to rescues**, cost = 0.04% of funds.
- **10,000 MAU:** $1.00 cost, **$2,258.40 to rescues**, cost = 0.04%.
- **20,000 MAU:** $2.00 cost, **$4,516.80 to rescues**, cost = 0.04%.
- Even at 0.25× conversion, hosting is 0.14% of rescue funds.

Platform revenue at 1,000 MAU is about $10/month from the Forever Card share against $0.10 hosting. The bottleneck is trust and conversion, not compute. The live slider on the site exposes every assumption.

## Privacy, safety, and realism

- **No image upload.** Images are read via canvas → tensor in the tab; no server endpoint exists. The card link omits the image.
- **Abuse friction:** 12 MB and 40 MP caps, MIME allowlist, SHA-256 same-photo dedupe (one demo pledge per photo), hidden honeypot, 1.5 s dwell time, 12 payments/hour browser limit, escaped user text, and a visible ledger reset.
- **Production path:** Cloudflare Turnstile, edge rate limits, Stripe Payment Links/Intents with server recomputation and signed webhooks, verified rescue onboarding/KYC, public payout ledger, moderation and refunds. No live PetFinder.my scraping; only official Kaggle data.
- **Honest limitations:** individual photo scores are uncertain; the browser MLP trails the offline HGB; the flag head is weak for Action/Blur; the Adoption model is trained on 2019–2021 Malaysian listings and may drift. These are documented on the page and in the model card.
- **Next:** int8/WebGPU to shrink first load from ~38 MB to ~8 MB, add a QR to exported cards, pilot with one shelter, and replace simulated payments with Stripe test-mode + webhook receipts.

## Reproduce

The public notebook walks through data loading, PawPularity baselines, DeIT embedding + ridge CV, 12-flag CV, Adoption HGB + MLP + ONNX export parity. The repo contains the static site, training/export scripts, model card, cost model and architecture notes. The site itself needs only `python3 -m http.server`.

**Built for PetFinder.my — AI Fur Good 2027.** Four sample images come from the PawPularity train split; model weights derive from Apache-2.0 DeIT-Tiny; ONNX Runtime Web is MIT. Demo payments are simulated.