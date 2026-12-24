# PawSpark model card

Two small, honest models packaged for browser inference. Nothing here is a medical or behavioural verdict about a pet; both are prioritisation and coaching signals.

## 1. Photo model — `pawspark_petnet.onnx`

**Purpose.** Estimate a photo's PawPularity (0–100) and 12 photo-attribute flags so PawSpark can give rescue pets actionable photo coaching and turn the score into a fundraising prompt.

**Architecture.**
- Backbone: `facebook/deit-tiny-distilled-patch16-224` (frozen; 12 transformer blocks, 22M parameters, 192-d CLS token).
- Input: center-cropped 224×224 RGB, ImageNet mean/std (`[0.485,0.456,0.406]` / `[0.229,0.224,0.225]`). Browser preprocessing reproduces the Hugging Face `DeiTImageProcessor` (resize shortest edge → center crop; high-quality canvas smoothing).
- Score head: `StandardScaler(embedding)` → Ridge(alpha=1000), fit on all 9,912 photos. Coeff/intercept are baked into the ONNX graph with a 0–100 clamp.
- Flag head: 192→256 (LayerNorm, GELU, Dropout 0.2) → 128 (LayerNorm, GELU, Dropout 0.1) → 12 logits, sigmoid outputs. Full fit at the median CV-best epoch (8) to avoid the overfitting seen at epoch 30–45.
- Output: `score` [1] float32 0–100, `flags` [1,12] float32 probabilities.
- Size: 22.56 MB fp32, single file, no external weights.

**Data.** PetFinder.my Pawpularity train split (n = 9,912; 8 test rows unused for training). Labels come from PetFinder.my listing engagement; they reflect a 2021 Malaysian website context, not universal human preference.

### Validation (5-fold KFold, shuffle=True, random_state=42)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Constant training mean (38.039) | 20.591 | 15.426 | 0.000 |
| Frozen DeIT embedding → Ridge(alpha=1000) | 18.711 | 13.870 | 0.174 |
| Embedding + 12 ground-truth flags → Ridge(alpha=1000) | 18.709 | 13.867 | 0.174 |

Alpha sweep (embedding only): 0.1 → 18.786; 10 → 18.784; 100 → 18.770; 300 → 18.747; 1000 → 18.711; 3000 → 18.718.

The browser model uses the embedding-only head. Adding 12 flags changes CV RMSE by 0.0018 — not meaningful, so we do not pretend the flags improve the score. Flags are used only for coaching.

### Error analysis — where the score fails

| True PawPularity band | RMSE | Mean bias (pred − true) |
|---|---:|---:|
| 0–19 | 25.9 | +23.4 |
| 20–39 | 10.3 | +6.3 |
| 40–59 | 12.0 | −7.6 |
| 60–79 | 26.3 | −24.1 |
| 80–100 | 46.3 | −44.8 |

The model shrinks predictions toward the mean. That is why the UI shows a ±18.7 RMSE band and the training median (33), not a confident single score. It is useful for relative photo clues and aggregate patterns; it must not be used to reject a pet, rank adopters, or claim a photo is “bad”.

### 12-flag head (5-fold CV, KFold same splits)

Macro AUC **0.8446**.

| Flag | AUC | F1 @0.5 |
|---|---:|---:|
| Subject Focus | 0.857 | 0.000 |
| Eyes | 0.782 | 0.879 |
| Face | 0.842 | 0.950 |
| Near | 0.921 | 0.950 |
| Action | 0.544 | 0.000 |
| Accessory | 0.824 | 0.242 |
| Group | 0.877 | 0.503 |
| Collage | 0.970 | 0.726 |
| Human | 0.938 | 0.751 |
| Occlusion | 0.927 | 0.691 |
| Info | 0.927 | 0.612 |
| Blur | 0.727 | 0.038 |

**Weak flags:** Action is near random; Blur is weak; rare positives (Subject Focus, Action) yield F1 0.0 at 0.5 because the model predicts low probabilities. The app treats flags as soft hints, thresholds them asymmetrically (good flags need P<0.45 to warn; risk flags need P>0.55), and never blocks a card on a flag.

### Intended use / out of scope

- **Use:** coaching rescuers on composition, generating a shareable card, aggregating photo-quality patterns, testing whether a retake changes model flags.
- **Do not use:** as a medical diagnosis, breed identification, temperament assessment, adoption guarantee, or grounds for euthanasia/transfer decisions.
- **Bias:** training photos are user-uploaded listings from one platform; lighting, phone quality, text stickers, collage styles and cultural photo conventions vary by shelter and region. `Info` and `Collage` flags partly encode platform-specific posting habits, not pet quality.
- **Privacy:** the browser resizes and reads the photo locally. No upload endpoint exists in the demo.

## 2. Adoption model — `adopt_mlp.onnx` + `adopt_browser_model.json`

**Purpose.** Give a rescue a quick, private way to rank which pets may need the next spotlight; not a prediction about any adopter.

**Features (49).**
- Numeric (11, standardized): `Age`, `Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`, `has_name`, `name_len`, `desc_len`, `desc_words`, `age_is_0`, `free`.
- Categorical one-hot (38): `Type`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`, `Gender`, `State`.
- No image input in this model; the photo result is shown alongside as a separate coaching signal.

**Architecture.** MLP 49→64→32→5 with LayerNorm, GELU, Dropout 0.2, AdamW, cosine schedule, 35 epochs full fit (median CV best epoch = 26, floor 35). Logistic regression (same features) in `adopt_browser_model.json` is the offline fallback if ONNX fails.

**Data.** PetFinder.my Adoption Prediction train (n = 14,993). Target `AdoptionSpeed`: 0 = 0–7 days, 1 = 8–30, 2 = 31–90, 3 = 91–120, 4 = 121+ days / not adopted.

### Validation (5-fold StratifiedKFold, random_state=42)

| Model | Accuracy | Macro-F1 | QWK |
|---|---:|---:|---:|
| Majority class | 0.280 | 0.088 | 0.000 |
| Offline HGB, tabular only | 0.433 | 0.344 | 0.372 |
| Offline HGB, tabular + TF-IDF→SVD(128) | **0.442** | **0.356** | **0.388** |
| Browser MLP (49 features) | 0.386 | 0.291 | 0.287 |
| Logistic fallback (49 features) | 0.357 | 0.263 | 0.222 |

**Browser MLP confusion matrix (rows true, cols pred):**

```
[[   0, 145,   92,  24,  149],
 [   1, 976, 1044, 200,  869],
 [   1, 816, 1424, 501, 1295],
 [   1, 490,  999, 611, 1158],
 [   0, 420,  737, 260, 2780]]
```

Class 0 recall is **0.0%** for the MLP (4.6% for HGB) — the model almost never predicts “within 7 days”. Class 4 recall is 66% for the MLP, so long-stay risk is mostly driven by class-4 probability. The UI displays all five probabilities and frames the output as triage.

### Intended use / out of scope

- **Use:** queue prioritisation, deciding where to spend limited social/photo effort, sparking a conversation with a shelter.
- **Do not use:** deny adoption, set fees, judge adopter suitability, or infer a pet's “worth”.
- **Context:** Malaysian listings 2019–2021; state effects, breed popularity and platform traffic shift over time. A production pilot should recalibrate on the partner shelter's own outcomes.

## 3. Reproducibility

- Notebook: `notebook/pawspark_kaggle.ipynb` (Kaggle: see writeup link).
- Scripts in `scripts/`: `train_pawpularity.py`, `train_flag_head.py`, `train_adoption.py`, `train_adoption_mlp.py`, `export_petnet.py`.
- ONNX parity: PyTorch vs ONNX Runtime max score diff 1.1e-5, max flag diff 2.1e-6 across 4 real samples and random input; browser smoke-tested after export.
- Determinism: fixed seeds 42 (CV splits) and 123 (full fits); embedding extraction is deterministic on CPU/GPU with DeIT-Tiny in eval mode.

## 4. Known failure modes & mitigations

| Failure | Seen in | Mitigation in product |
|---|---|---|
| Extreme scores compressed toward ~39 | Error analysis | Show ±18.7 band + median; no pass/fail labels |
| Action flag near random | Per-flag AUC 0.544 | Soft hint only; never used in score |
| Class 0 never predicted | MLP CV | Show probabilities and long-stay risk; caveat under result |
| Browser resize differs slightly from PIL | Smoke test flags near threshold | High-quality smoothing; thresholds have margin; flags treated softly |
| Model download is 22.6 MB + 15 MB runtime | First load | Cache after first run; progress copy; no server bill |
| Demo payments could be spammed | Threat model | Honeypot, dwell time, 12/hour cap, same-photo dedupe, ledger reset; production adds Turnstile/Stripe Radar/idempotency |
| Sticker/text-heavy photos | Dataset flags | Info/Collage flags feed advice; a rescuer can still share the card |

## 5. Ethical notes

PawSpark's goal is more attention and money for rescue pets, not a beauty contest. We deliberately avoid “good/bad pet” language, show uncertainty, keep the human in control, keep images off servers, and make the funding split visible before checkout. Any real deployment should partner with shelters, publish a payout ledger, and allow a rescue to opt out of photo scoring entirely.