# PawSpark — 3-minute demo video script

**Target length:** 2:40–2:55 (hard limit 3:00).  
**Format:** 1920×1080, narrated screen recording of the live static site + short caption overlays. No paid-media assets; all visuals are the real product UI.

## Narration (final, TTS source)

**[0:00–0:16] 1. Hook — the product in one sentence**  
Every rescue pet gets one photo to win a stranger's heart. PawSpark turns that photo into a better shot, a shareable pet card, and a real pledge for the shelter. All in the browser, in under a second.

**[0:16–0:34] 2. The problem**  
Shelters rarely have a photographer or a growth team. PawSpark starts with the Pet Finder Paw Pularity and Adoption Speed datasets, but it optimizes for a loop that actually funds rescues: a better photo, more shares, and a pledge attached to the moment someone cares.

**[0:34–1:10] 3. Photo Studio — a real model on the visitor's device**  
Let's open a real rescue photo. The De I T Tiny vision model runs locally with O N N X Runtime Web, so the image never leaves this tab. It estimates a Paw Pularity band, and a small multi label head gives twelve photo quality flags. The coaching tips are practical: crop closer, brighten the face, remove clutter. The model is not a judge. Predictions shrink toward the mean, so the interface shows a range and explains its error.

**[1:10–1:42] 4. From score to funding — Pet Card and PawPledge**  
One click turns the result into a Pet Card. I can edit the pet's name and shelter, download a print ready P N G, and copy a challenge link. Then round the score into a Paw Pledge. Forty points at twenty five cents is ten dollars. Ninety percent goes to the shelter, ten percent covers estimated payment processing, and the platform fee is zero.

**[1:42–2:08] 5. Shelter Triage — who needs the spotlight now**  
For shelters, a second model screens Adoption Speed from forty nine profile features. The urgent sample predicts a long stay, with around ninety percent long stay risk and an expected wait over five months. It is a screening aid, not a decision, so all five probabilities are shown.

**[2:08–2:34] 6. Honest validation — five fold cross validation**  
The evidence is deliberately honest. Five fold cross validation: a frozen De I T embedding plus ridge gets an R M S E of eighteen point seven against twenty point six for the constant mean baseline. The twelve flag head reaches a macro A U C of zero point eight four five. Adoption Speed reaches zero point four four two accuracy and zero point three eight eight Q W K offline, and zero point three eight six accuracy in the browser. Weak flags like Action, and rare class recall, are disclosed in the model card.

**[2:34–2:55] 7. Near-zero operating cost + close**  
Because inference runs on the visitor's device and hosting is static, one thousand monthly active users cost about ten cents, while estimated shelter pledges are about two hundred twenty six dollars. Payments are simulated in this demo, with a clear production path. Links are in the description. One photo can be a second chance. Thanks for watching.

## Shot list / timing guide

| Time | Visual (real UI capture) | Captions / motion |
|---|---|---|
| 0:00–0:16 | Hero + Piggy sample card; subtle push-in | Title: “PawSpark — one photo, a second chance” |
| 0:16–0:34 | Photo Studio header, score ring, 12-flag audit | Callout: “Runs 100% in your browser” |
| 0:34–1:10 | Click sample Piggy → inference; scroll flags and tips | Highlight score band + top 3 tips |
| 1:10–1:42 | Pet Card section: edit name/shelter, download PNG; pledge selector, checkout button, ledger row | Show “40 × $0.25 = $10.00”, 90% shelter |
| 1:42–2:08 | Shelter Triage: load urgent sample → class bars, long-stay risk, actions | Callout: “Screening, not a decision” |
| 2:08–2:34 | Model card / Impact metrics (scrolled table) | Lower-third: real 5-fold CV numbers |
| 2:34–2:55 | Impact calculator: MAU 1,000 → $0.10 cost / ~$226 shelter funds; end card with URLs | End card: live demo, GitHub, Kaggle notebook |

## Captions / on-screen text (for ffmpeg or editing)

- `One photo. One score. One pledge.`
- `Photo never leaves this tab — ONNX Runtime Web`
- `40 pts × $0.25 = $10.00 → 90% to the shelter`
- `Long-stay risk ≈ 90% — screening aid, not a decision`
- `5-fold CV: RMSE 18.71 (vs 20.59 constant) · flags macro-AUC 0.845`
- `1,000 MAU ≈ $0.10 infra · ≈ $226 shelter funds`
- `Demo payments are simulated.`

## Assets and production notes

- Live demo: https://lexlee-ai.github.io/pawspark/
- Repo: https://github.com/LexLee-AI/pawspark
- Notebook: https://www.kaggle.com/code/ijokok/pawspark-ai-fur-good
- All sample photos come from the public PawPularity train split and are credited in the README.
- Recorded with Playwright Chromium at 1920×1080 from the local static build; narration generated from the script above; final cut 1920×1080 H.264/AAC MP4, 2:55 (≤ 3:00).
- Video file: `video/pawspark-demo.mp4`; cover image: `video/cover.png`.