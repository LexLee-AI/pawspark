# Architecture, data flow, and trust boundaries

## 1. One static page, three local models

```
┌──────────────────────────── browser (no upload endpoint) ───────────────────────────┐
│                                                                                     │
│  index.html + style.css + app.js                                                    │
│     │                                                                               │
│     ├─ Photo Studio                                                                 │
│     │    File → canvas center-crop 224×224 → ImageNet normalize → Float32 tensor     │
│     │    ONNX Runtime Web (WASM, 1 thread) → pawspark_petnet.onnx                    │
│     │      DeIT-Tiny (frozen) → 192-d CLS ─┬─ ridge head → score [0..100]            │
│     │                                     └─ MLP head → 12 flag probabilities       │
│     │    → score + ±18.7 RMSE band + flag audit + 3 tips                            │
│     │                                                                               │
│     ├─ Pet Card                                                                     │
│     │    HTML live preview; Canvas 2D export → 1080×1350 PNG download               │
│     │    Challenge link = URL query params only (no image)                         │
│     │                                                                               │
│     ├─ PawPledge / Forever Card (demo)                                              │
│     │    amount math → checkout modal → validation (honeypot, dwell, hash, rate)     │
│     │    → simulated receipt in localStorage ledger                                 │
│     │                                                                               │
│     └─ Shelter Triage                                                               │
│          form → 49-feature vector → adopt_mlp.onnx → 5 softmax probs                │
│          (fallback: logistic regression from adopt_browser_model.json)              │
│          → predicted class, long-stay risk, expected days, next actions             │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

Hosting: GitHub Pages serves `index.html` and `assets/**` as static files. No server, database, secrets, API keys, analytics, or third-party scripts. Fonts are system fonts, so there is no external font request either.

## 2. Model packaging

`scripts/export_petnet.py` (and the notebook) builds one Torch module and exports it with `torch.onnx.export` (opset 17, static `[1,3,224,224]` input):

- `backbone`: `AutoModel.from_pretrained("facebook/deit-tiny-distilled-patch16-224")`, eval mode, frozen.
- `score`: embedding → `(emb − s_mean) / s_scale` → `@ s_coef` + `s_intercept` → clamp(0,100). Ridge(alpha=1000) fit on all 9,912 train rows, embedding-only.
- `flags`: embedding → z-score (`f_mu`, `f_sd`) → `FlagHead(192→256→128→12)` → sigmoid. Full fit at median CV best epoch = 8 to avoid overfitting (CV loss started rising after ~10 epochs).
- ONNX initializers are consolidated into a single 22.56 MB `.onnx` file (no `.onnx.data` sidecar), so the browser fetches one URL.
- Parity check: PyTorch vs ONNX Runtime on four real photos + a random tensor: max score diff 1.1e-5, max flag diff 2.1e-6.

`adopt_mlp.onnx` is 25 KB: 49→64→32→5 with LayerNorm/GELU/Dropout (eval), exported via `torch.onnx.export`, 35 epochs full fit; `adopt_mlp_model.json` stores feature order, category lists, numeric mean/scale, and CV metrics. `adopt_browser_model.json` stores logistic coefficients used only if ONNX fails.

### Browser preprocessing parity

The live site implements the same transform as `DeiTImageProcessor`:
1. Draw the image into a 224×224 canvas using a centered square crop (`side = min(w,h)`) with `imageSmoothingQuality = 'high'`.
2. Convert RGB to Float32, rescale 1/255, normalize with mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`.
3. Layout CHW, shape `[1,3,224,224]`, tensor name `pixel_values`.

Resampling differs slightly between Canvas and PIL bicubic; flags near the threshold can flip (observed 7/12 vs 6/12 clear on one sample). We use asymmetric thresholds (0.45/0.55) and soft hint language to absorb this.

### Runtime

- ONNX Runtime Web **1.31.1 WASM build** self-hosted at `assets/vendor/ort.min.js` + `ort-wasm-simd-threaded.mjs` + `.wasm` (15 MB). No CDN, no network dependency beyond our origin.
- `ort.env.wasm.numThreads = 1` so we do **not** need COOP/COEP cross-origin isolation headers (GitHub Pages cannot set them anyway).
- Sessions are created lazily on first use and kept for the page lifetime. The browser caches the 22.6 MB model and 15 MB WASM across reloads.
- If the photo model fails, the UI shows a plain error and does not fabricate a score. If the Adoption ONNX fails, triage falls back to the JSON logistic model.

## 3. Data flow and privacy

- **Uploaded images never leave the tab.** `URL.createObjectURL(file)` feeds an `Image` → canvas → tensor. There is no `fetch`/XHR to a server for image bytes, no storage of pixels, no analytics.
- **The card image is rendered locally** and downloaded from a blob URL. The challenge link contains only `pet`, `score`, `shelter`, `rate` — no image.
- **Ledger** lives in `localStorage` under `pawspark_ledger_v1` and can be reset from Impact. It stores demo payment metadata (payer name/email entered in the demo checkout, amount, shelter, pet, hash, timestamp). No real payment data is collected; email is only displayed in the local record and never transmitted.
- **Model files** are static downloads; the server sees a normal asset fetch, not the user's photo.

### Production privacy changes

If Stripe Payment Links are added, checkout happens on Stripe's hosted page; PawSpark would store only a payment reference and receipt metadata. A production ledger needs a server/database, retention policy, delete-on-request, and a privacy notice. Image inference can remain 100% client-side.

## 4. Trust & safety (implemented vs. production path)

### Implemented client-side friction

| Control | Where | What it does |
|---|---|---|
| MIME + extension allowlist | `handleFile` | JPG/PNG/WebP only |
| 12 MB size cap | `handleFile` | rejects oversized files before decode |
| 40 MP pixel cap | `handleFile` | avoids memory blow-ups from decompression bombs |
| SHA-256 photo hash | `sha256Hex` | identifies duplicate uploads; stored only in the local ledger |
| Same-photo dedupe | checkout | blocks a second pledge or premium purchase for the same hash until the demo ledger is reset |
| Honeypot field | checkout modal | hidden input; bots that fill it are rejected silently |
| Dwell-time check | checkout | must wait ≥1.5 s after opening before submit |
| Name/email validation | checkout | rejects empty/obvious invalid input |
| Rate limit | checkout | max 12 demo payments per hour per browser |
| Safe text rendering | card/ledger/triage | user strings are inserted with `textContent` or `esc()`; no user HTML injection |
| No server secrets | whole site | nothing to steal; no API keys in the bundle |
| No live scraping | whole project | only official Kaggle datasets and four sample photos |
| Reset control | Impact | user/judge can clear the local demo ledger |

These are deliberately visible in the code (not hidden in an obfuscated bundle) and are enough for a demo, not for real money.

### Production path

1. **Cloudflare Turnstile** on pledge/premium actions; verify token in the edge function.
2. **Edge rate limits** by IP + account; per-hash and per-email velocity checks.
3. **Stripe Payment Links / PaymentIntents** with **idempotency keys**; never trust client amounts — recompute the split server-side from a signed quote or fixed price ID.
4. **Signed Stripe webhook** writes the ledger row and sends the receipt; client success screen only reads server state.
5. **Rescue onboarding**: verified bank account, KYC, payout schedule, public ledger; no payouts to unverified accounts.
6. **Moderation**: report button for cards, text length caps, blocked-slur list; human review queue for abuse reports.
7. **Monitoring**: uptime check on the static page + a small serverless health endpoint; Sentry for client errors; no photo content logs.
8. **Abuse response**: refund/chargeback playbook, ledger correction entries (append-only), incident contact.

## 5. Deploy & rollback

- **Deploy:** commit + push to `main`; GitHub Pages publishes the root. No build step, no npm runtime, no CI secrets.
- **Rollback:** revert to a previous commit (Pages deploys on push). Model files are versioned alongside code; if a model regresses, revert the file and bump the `?v=` asset query.
- **Cache:** `index.html` references `assets/app.js?v=`, `assets/style.css?v=`, `assets/vendor/ort.min.js?v=`; increment when those change. Model URLs are not query-versioned but are immutable once deployed.
- **Testing:** browser smoke tests cover sample analysis, upload, card PNG download, copy link, pledge/premium checkout, ledger persistence, urgent triage, reset. A production CI would add Playwright on Chromium + Mobile Safari.

## 6. Known technical debts

- Single 1-thread WASM inference: fast enough for a demo, not benchmarked across low-end Android; next step is WebGPU with WASM fallback and an int8/quantized backbone (~6 MB).
- Canvas resize vs PIL resize small flag differences (documented).
- Local ledger is client-controlled; fine for demo, unacceptable for real money.
- No service worker/PWA; browser HTTP cache handles repeat loads.
- No automated accessibility audit yet; semantic labels, focus styles, skip link, `aria-live` regions are in place.
- Domain/site link and QR code on exported card: QR would make sharing easier; currently the card text points to PawSpark without a URL. Add a QR in v2.